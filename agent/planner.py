"""
自然语言意图规划器。

优先调用 OpenAI 兼容的本地/云端大模型将中文指令解析为结构化计划；
当大模型未配置、不可达、超时或返回内容无法解析时，自动降级为确定性的
中文规则解析器，保证离线环境与单元测试稳定可用。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx

from shared.contracts import AgentActionStep, AgentChatRequest, ShieldMode

DEFAULT_LLM_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_LLM_API_KEY = "local-no-key-needed"
DEFAULT_LLM_MODEL = "qwen4"
DEFAULT_LLM_TIMEOUT = 12.0

ALLOWED_TOOL_NAMES = {
    "list_media_and_whitelists",
    "plan_privacy_workflow",
    "run_video_privacy_shield",
    "run_privacy_redteam_audit",
}

MODE_LABELS: Dict[ShieldMode, str] = {
    ShieldMode.PROPOSED_FREQ_SCRAMBLE: "抗压缩频域扰动",
    ShieldMode.PROPOSED_ADAPTIVE_BLUR: "自适应模糊",
    ShieldMode.BASELINE_FRAME_FIXED: "固定帧基线",
    ShieldMode.BASELINE_ALL_MASK: "全员打码",
}

MODE_ALIASES: Dict[str, ShieldMode] = {
    "proposed_freq_scramble": ShieldMode.PROPOSED_FREQ_SCRAMBLE,
    "freq_scramble": ShieldMode.PROPOSED_FREQ_SCRAMBLE,
    "proposed_adaptive_blur": ShieldMode.PROPOSED_ADAPTIVE_BLUR,
    "adaptive_blur": ShieldMode.PROPOSED_ADAPTIVE_BLUR,
    "baseline_frame_fixed": ShieldMode.BASELINE_FRAME_FIXED,
    "frame_fixed": ShieldMode.BASELINE_FRAME_FIXED,
    "baseline_all_mask": ShieldMode.BASELINE_ALL_MASK,
    "all_mask": ShieldMode.BASELINE_ALL_MASK,
}

_TIME_TOKEN = (
    r"(?:\d+:\d{1,2}(?::\d{1,2})?(?:\.\d+)?"
    r"|\d+(?:\.\d+)?\s*(?:毫秒|ms|秒|s|sec(?:ond)?s?))"
)
_TIME_RANGE_RE = re.compile(
    rf"(?P<start>{_TIME_TOKEN})\s*(?:到|至|~|～|—|–|-|to)\s*(?P<end>{_TIME_TOKEN})",
    re.IGNORECASE,
)
_TIME_RANGE_SHARED_UNIT_RE = re.compile(
    r"(?P<start>\d+(?:\.\d+)?)\s*(?:到|至|~|～|—|–|-|to)\s*"
    r"(?P<end>\d+(?:\.\d+)?)\s*(?P<unit>毫秒|ms|秒|s|sec(?:ond)?s?)",
    re.IGNORECASE,
)
_TIME_PREFIX_RE = re.compile(
    r"(?:前|开头|最开始)\s*(?P<end>\d+(?:\.\d+)?)\s*(?P<unit>毫秒|ms|秒|s|sec(?:ond)?s?)",
    re.IGNORECASE,
)
_CRF_RE = re.compile(r"(?:crf|质量因子|qp)\s*[:=：]?\s*(\d{1,3})", re.IGNORECASE)

_PLAN_ONLY_RE = re.compile(
    r"先别执行|先不要执行|不要执行|别执行|不执行|暂不执行|不实际执行|"
    r"仅(?:生成|返回|输出|提供)?(?:执行)?计划|只(?:生成|返回|列出|输出|做)?(?:个|一份)?(?:执行)?计划|"
    r"仅规划|只规划|仅方案|列出(?:步骤|执行)?计划|步骤计划|先规划|先看看|"
    r"仅计划|dry[\s-]?run|plan\s*only",
    re.IGNORECASE,
)

_AUDIT_NEGATION_RE = re.compile(
    r"(?:不|无需|不用|跳过|别|取消|免除?|不需要|不做|不进行)[^，。；;\n]{0,8}"
    r"(?:体检|审计|红蓝|复检|审核|隐私检查|隐私检测)"
)
_AUDIT_KEYWORDS_RE = re.compile(
    r"体检|红蓝|审计|复检|审核|隐私检查|隐私检测|安全检测|安全体检|"
    r"微信|wechat|二次压缩|再压缩|audit|red[\s-]?team",
    re.IGNORECASE,
)

_DEBUG_NEGATION_RE = re.compile(
    r"(?:不|不要|别|关闭|禁用|去掉|无需|跳过)[^，。；;\n]{0,6}"
    r"(?:调试框|调试|debug|画框|标注框)"
)
_DEBUG_KEYWORDS_RE = re.compile(
    r"调试框|开启调试|显示调试|画调试|边界框|标注框|画出框|"
    r"debug|draw_debug",
    re.IGNORECASE,
)

_WHITELIST_NEGATION_RE = re.compile(
    r"(?:不|不要|不用|别|关闭|禁用|取消|无需|跳过|去除|去掉)[^，。；;\n]{0,6}"
    r"(?:使用|启用|开启)?(?:白名单|whitelist|保留(?:我|自己|本人)|豁免)",
    re.IGNORECASE,
)
_WHITELIST_RE = re.compile(r"白名单|whitelist|保留(?:我|自己|本人)|豁免", re.IGNORECASE)

_ALL_MASK_NEGATION_RE = re.compile(
    r"(?:不|不要|不用|别|避免|切勿)[^，。；;\n]{0,6}"
    r"(?:全员|全部人|所有人|(?<!安)全体|全屏打码|全部打码|全员打码|all[\s_-]?mask)",
    re.IGNORECASE,
)
_ALL_MASK_RE = re.compile(
    r"全员|全部人|所有人|(?<!安)全体|全屏打码|全部打码|全员打码|all[\s_-]?mask", re.IGNORECASE
)
_FREQ_RE = re.compile(r"频域|扰动|抗压缩|freq|scramble", re.IGNORECASE)
_ADAPTIVE_RE = re.compile(r"自适应|模糊|柔化|blur|adaptive", re.IGNORECASE)
_FIXED_RE = re.compile(r"固定帧|固定|基线|frame[\s_-]?fixed|baseline", re.IGNORECASE)


@dataclass
class PlanIntent:
    """结构化意图对象，描述一次自然语言请求解析出的执行参数。"""

    mode: ShieldMode = ShieldMode.PROPOSED_FREQ_SCRAMBLE
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    draw_debug: bool = False
    auto_audit: bool = False
    audit_crf: int = 28
    use_whitelist: bool = False
    plan_only: bool = False
    plan_summary: str = ""
    source: str = "fallback"


@dataclass
class PlanOutput:
    """规划结果：面向返回的步骤、中文摘要以及内部意图。"""

    plan_summary: str
    steps: List[AgentActionStep]
    intent: PlanIntent
    execute: bool = True


def get_llm_config() -> Tuple[str, str, str]:
    """读取 LLM 环境变量配置。"""

    base_url = os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL).strip()
    api_key = os.getenv("LLM_API_KEY", DEFAULT_LLM_API_KEY).strip()
    model = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    return base_url, api_key, model


def _llm_disabled(base_url: str) -> bool:
    return base_url.lower() in {"", "off", "none", "disabled", "0", "false", "null"}


def _parse_time_token(token: str) -> Optional[float]:
    """将 `mm:ss` / `hh:mm:ss` / `5s` / `5秒` 等时间写法转换为浮点秒数。"""

    token = token.strip().lower()
    if not token:
        return None
    if ":" in token:
        parts = token.split(":")
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            return None
        total = 0.0
        for num in nums:
            total = total * 60.0 + num
        return round(total, 3)
    match = re.search(r"\d+(?:\.\d+)?", token)
    if not match:
        return None
    value = float(match.group(0))
    if "ms" in token or "毫秒" in token:
        return round(value / 1000.0, 3)
    return round(value, 3)


def extract_time_range(text: str) -> Tuple[Optional[float], Optional[float]]:
    """从中文指令中提取形如 `0:05 到 0:20`、`5秒到20秒`、`0 到 3 秒`、`前 3 秒` 的时间区间。"""

    match = _TIME_RANGE_RE.search(text)
    if match:
        start = _parse_time_token(match.group("start"))
        end = _parse_time_token(match.group("end"))
    else:
        shared = _TIME_RANGE_SHARED_UNIT_RE.search(text)
        if shared:
            unit = shared.group("unit")
            start = _parse_time_token(f"{shared.group('start')}{unit}")
            end = _parse_time_token(f"{shared.group('end')}{unit}")
        else:
            prefix = _TIME_PREFIX_RE.search(text)
            if not prefix:
                return None, None
            start = 0.0
            end = _parse_time_token(f"{prefix.group('end')}{prefix.group('unit')}")
    if start is not None and start < 0:
        start = 0.0
    if end is not None and end < 0:
        end = None
    if start is not None and end is not None and end < start:
        start, end = end, start
    return start, end


def extract_mode(text: str) -> ShieldMode:
    """按关键词优先级识别四种 ShieldMode（排除否定句误触发）。"""

    if _ALL_MASK_RE.search(text) and not _ALL_MASK_NEGATION_RE.search(text):
        return ShieldMode.BASELINE_ALL_MASK
    if _FREQ_RE.search(text):
        return ShieldMode.PROPOSED_FREQ_SCRAMBLE
    if _ADAPTIVE_RE.search(text):
        return ShieldMode.PROPOSED_ADAPTIVE_BLUR
    if _FIXED_RE.search(text):
        return ShieldMode.BASELINE_FRAME_FIXED
    return ShieldMode.PROPOSED_FREQ_SCRAMBLE


def normalize_mode(value: Any) -> Optional[ShieldMode]:
    """将 LLM 输出的模式字段规范化为 ShieldMode。"""

    if value is None:
        return None
    if isinstance(value, ShieldMode):
        return value
    key = str(value).strip().lower()
    if key in MODE_ALIASES:
        return MODE_ALIASES[key]
    try:
        return ShieldMode(key)
    except ValueError:
        # 尝试用中文标签反查
        for mode, label in MODE_LABELS.items():
            if label == value or label in str(value):
                return mode
    return None


def clamp_crf(value: Any, default: int = 28) -> int:
    """将 CRF 限制在契约允许的 18~40 区间内。"""

    try:
        number = int(float(value))
    except (TypeError, ValueError):
        number = default
    return max(18, min(40, number))


def extract_crf(text: str) -> Tuple[int, bool]:
    """提取 CRF 数值，返回 (CRF, 是否显式提到 CRF)。"""

    match = _CRF_RE.search(text)
    if match:
        return clamp_crf(match.group(1)), True
    if re.search(r"微信|wechat|二次压缩|社交平台", text, re.IGNORECASE):
        return 30, False
    return 28, False


def detect_plan_only(text: str) -> bool:
    return bool(_PLAN_ONLY_RE.search(text))


def detect_auto_audit(text: str, explicit_crf: bool = False) -> bool:
    if _AUDIT_NEGATION_RE.search(text):
        return False
    return bool(_AUDIT_KEYWORDS_RE.search(text)) or explicit_crf


def detect_draw_debug(text: str) -> bool:
    if _DEBUG_NEGATION_RE.search(text):
        return False
    return bool(_DEBUG_KEYWORDS_RE.search(text))


def detect_use_whitelist(text: str) -> bool:
    if _WHITELIST_NEGATION_RE.search(text):
        return False
    return bool(_WHITELIST_RE.search(text))


def fallback_parse(instruction: str) -> PlanIntent:
    """确定性规则兜底解析器。"""

    text = instruction or ""
    start_sec, end_sec = extract_time_range(text)
    mode = extract_mode(text)
    crf, explicit_crf = extract_crf(text)
    auto_audit = detect_auto_audit(text, explicit_crf)
    draw_debug = detect_draw_debug(text)
    use_whitelist = detect_use_whitelist(text)
    plan_only = detect_plan_only(text)
    return PlanIntent(
        mode=mode,
        start_sec=start_sec,
        end_sec=end_sec,
        draw_debug=draw_debug,
        auto_audit=auto_audit,
        audit_crf=crf,
        use_whitelist=use_whitelist,
        plan_only=plan_only,
        source="fallback",
    )


def format_seconds(value: float) -> str:
    """将秒数格式化为 `m:ss` 或带小数的可读形式。"""

    if value < 0:
        value = 0.0
    if abs(value - round(value)) < 1e-6:
        total = int(round(value))
        minutes, seconds = divmod(total, 60)
        return f"{minutes}:{seconds:02d}"
    return f"{value:.2f}s"


def describe_time_range(start_sec: Optional[float], end_sec: Optional[float]) -> str:
    if start_sec is not None and end_sec is not None:
        return f"{format_seconds(start_sec)} 至 {format_seconds(end_sec)}（{start_sec:.2f}s ~ {end_sec:.2f}s）"
    if start_sec is not None:
        return f"从 {format_seconds(start_sec)}（{start_sec:.2f}s）开始"
    if end_sec is not None:
        return f"截至 {format_seconds(end_sec)}（{end_sec:.2f}s）"
    return "完整视频区间"


def build_plan_summary(
    intent: PlanIntent,
    *,
    video_id: Optional[str],
    whitelist_profile_id: Optional[str],
    execute: bool,
) -> str:
    """生成中文计划摘要。"""

    mode_label = MODE_LABELS.get(intent.mode, intent.mode.value)
    video_desc = f"视频 {video_id}" if video_id else "首个可用视频（自动选择）"
    time_desc = describe_time_range(intent.start_sec, intent.end_sec)

    if whitelist_profile_id:
        whitelist_desc = f"使用白名单档案 {whitelist_profile_id}"
    elif intent.use_whitelist:
        whitelist_desc = "启用白名单保护（自动匹配可用白名单）"
    else:
        whitelist_desc = "不启用白名单"

    extras: List[str] = []
    if intent.draw_debug:
        extras.append("开启调试框")
    if intent.auto_audit:
        extras.append(f"完成后按 CRF {intent.audit_crf} 执行红蓝安全体检")
    extra_desc = f"，并{'、'.join(extras)}" if extras else ""

    summary = (
        f"计划对{video_desc}的{time_desc}执行「{mode_label}」脱敏，"
        f"{whitelist_desc}{extra_desc}。"
    )
    if not execute:
        summary += "当前仅生成执行计划，不会向后端发起任何修改类请求。"
    return summary


def build_steps(
    intent: PlanIntent,
    *,
    video_id: Optional[str],
    whitelist_profile_id: Optional[str],
) -> List[AgentActionStep]:
    """根据意图构造标准化的工具调用步骤序列。"""

    shield_args: Dict[str, Any] = {
        "video_id": video_id,
        "mode": intent.mode.value,
        "whitelist_profile_id": whitelist_profile_id,
        "start_sec": intent.start_sec,
        "end_sec": intent.end_sec,
        "draw_debug": intent.draw_debug,
        "auto_audit": intent.auto_audit,
        "audit_crf": intent.audit_crf,
        "use_whitelist": intent.use_whitelist,
    }
    steps: List[AgentActionStep] = [
        AgentActionStep(tool_name="list_media_and_whitelists", arguments={}),
        AgentActionStep(tool_name="run_video_privacy_shield", arguments=shield_args),
    ]
    if intent.auto_audit:
        steps.append(
            AgentActionStep(
                tool_name="run_privacy_redteam_audit",
                arguments={
                    "job_id": None,
                    "simulate_reencode_crf": intent.audit_crf,
                },
            )
        )
    return steps


def _extract_json_object(content: str) -> Optional[Dict[str, Any]]:
    """从 LLM 返回文本中提取 JSON 对象（兼容 ```json 围栏）。"""

    if not content:
        return None
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except (ValueError, TypeError):
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, dict):
                return data
        except (ValueError, TypeError):
            return None
    return None


def _apply_llm_payload(base: PlanIntent, payload: Dict[str, Any]) -> PlanIntent:
    """将 LLM 解析出的字段合并到兜底意图上，保留合法与缺省值。"""

    intent = PlanIntent(**base.__dict__)
    intent.source = "llm"

    mode = normalize_mode(payload.get("mode") or payload.get("shield_mode"))
    if mode is not None:
        intent.mode = mode

    for key in ("start_sec", "end_sec"):
        if key in payload:
            raw = payload.get(key)
            if raw is None or raw == "":
                setattr(intent, key, None)
            else:
                try:
                    value = float(raw)
                    setattr(intent, key, max(0.0, round(value, 3)))
                except (TypeError, ValueError):
                    pass
    if (
        intent.start_sec is not None
        and intent.end_sec is not None
        and intent.end_sec < intent.start_sec
    ):
        intent.start_sec, intent.end_sec = intent.end_sec, intent.start_sec

    if "draw_debug" in payload:
        intent.draw_debug = bool(payload.get("draw_debug"))
    if "auto_audit" in payload:
        intent.auto_audit = bool(payload.get("auto_audit"))
    if "audit_crf" in payload or "crf" in payload:
        raw_crf = payload.get("audit_crf", payload.get("crf"))
        if raw_crf is not None:
            intent.audit_crf = clamp_crf(raw_crf, intent.audit_crf)
    if "use_whitelist" in payload:
        intent.use_whitelist = bool(payload.get("use_whitelist"))
    if "plan_only" in payload:
        intent.plan_only = bool(payload.get("plan_only"))
    elif "execute" in payload and payload.get("execute") is False:
        intent.plan_only = True

    summary = payload.get("plan_summary")
    if isinstance(summary, str) and summary.strip():
        intent.plan_summary = summary.strip()
    return intent


def _build_llm_messages(
    request: AgentChatRequest, fallback: PlanIntent
) -> List[Dict[str, str]]:
    system_prompt = (
        "你是视频隐私脱敏工作台 PrivacyShield Studio 的任务规划助手。"
        "请将用户的中文自然语言指令解析为严格 JSON 对象，不要输出任何额外解释。"
        "JSON 字段如下："
        "mode 取值必须是 proposed_freq_scramble（抗压缩频域扰动）、"
        "proposed_adaptive_blur（自适应模糊）、baseline_frame_fixed（固定帧基线）、"
        "baseline_all_mask（全员打码）之一；"
        "start_sec 与 end_sec 为数字秒数或 null；"
        "draw_debug 为布尔值（是否绘制调试框）；"
        "auto_audit 为布尔值（是否做红蓝安全体检/微信压缩体检）；"
        "audit_crf 为 18~40 的整数；"
        "use_whitelist 为布尔值（是否保留白名单中的主体）；"
        "plan_only 为布尔值（用户是否要求仅计划不执行）；"
        "plan_summary 为简洁的中文计划摘要。"
    )
    user_prompt = (
        f"用户指令：{request.instruction}\n"
        f"已知 video_id：{request.video_id}\n"
        f"已知 whitelist_profile_id：{request.whitelist_profile_id}\n"
        f"未启用大模型时的规则解析参考：mode={fallback.mode.value}, "
        f"start_sec={fallback.start_sec}, end_sec={fallback.end_sec}, "
        f"draw_debug={fallback.draw_debug}, auto_audit={fallback.auto_audit}, "
        f"audit_crf={fallback.audit_crf}, use_whitelist={fallback.use_whitelist}, "
        f"plan_only={fallback.plan_only}。"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def _call_llm(
    request: AgentChatRequest,
    fallback: PlanIntent,
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    client: Optional[httpx.AsyncClient] = None,
    timeout: float = DEFAULT_LLM_TIMEOUT,
) -> Optional[Dict[str, Any]]:
    """调用 OpenAI 兼容 /chat/completions 接口，失败时返回 None。"""

    base_url, api_key, model = get_llm_config()
    if _llm_disabled(base_url):
        return None

    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": _build_llm_messages(request, fallback),
    }

    own_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=timeout, transport=transport, trust_env=False)
    try:
        response = await client.post(url, json=payload, headers=headers)
        if response.status_code >= 400:
            return None
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
            )
        return _extract_json_object(str(content or ""))
    except Exception:
        return None
    finally:
        if own_client:
            await client.aclose()


def _extract_llm_steps(
    payload: Dict[str, Any],
    intent: PlanIntent,
    *,
    video_id: Optional[str],
    whitelist_profile_id: Optional[str],
) -> Optional[List[AgentActionStep]]:
    """如果 LLM 返回了合法步骤列表则直接采用，否则返回 None。"""

    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        return None
    steps: List[AgentActionStep] = []
    for raw in raw_steps:
        if not isinstance(raw, dict):
            return None
        tool_name = str(raw.get("tool_name") or raw.get("tool") or "").strip()
        if tool_name not in ALLOWED_TOOL_NAMES or tool_name == "plan_privacy_workflow":
            return None
        arguments = raw.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        steps.append(
            AgentActionStep(
                tool_name=tool_name,
                arguments=dict(arguments),
                status="planned",
                result_summary=raw.get("result_summary"),
            )
        )
    # 补齐关键默认字段，避免 LLM 遗漏导致执行器无法运行
    for step in steps:
        if step.tool_name == "run_video_privacy_shield":
            args = step.arguments
            if not args.get("mode"):
                args["mode"] = intent.mode.value
            if args.get("video_id") is None and video_id:
                args["video_id"] = video_id
            if args.get("whitelist_profile_id") is None and whitelist_profile_id:
                args["whitelist_profile_id"] = whitelist_profile_id
            args.setdefault("start_sec", intent.start_sec)
            args.setdefault("end_sec", intent.end_sec)
            args.setdefault("draw_debug", intent.draw_debug)
            args.setdefault("auto_audit", intent.auto_audit)
            args.setdefault("audit_crf", intent.audit_crf)
            args.setdefault("use_whitelist", intent.use_whitelist)
        elif step.tool_name == "run_privacy_redteam_audit":
            args = step.arguments
            args.setdefault("job_id", None)
            args.setdefault("simulate_reencode_crf", intent.audit_crf)
    return steps


async def plan_instruction(
    request: AgentChatRequest,
    *,
    llm_transport: Optional[httpx.AsyncBaseTransport] = None,
    llm_client: Optional[httpx.AsyncClient] = None,
    llm_timeout: float = DEFAULT_LLM_TIMEOUT,
    use_llm: bool = True,
) -> PlanOutput:
    """解析用户自然语言指令，返回结构化计划。"""

    fallback = fallback_parse(request.instruction)
    intent = fallback
    llm_steps: Optional[List[AgentActionStep]] = None
    llm_summary: Optional[str] = None

    if use_llm:
        payload = await _call_llm(
            request,
            fallback,
            transport=llm_transport,
            client=llm_client,
            timeout=llm_timeout,
        )
        if payload is not None:
            intent = _apply_llm_payload(fallback, payload)
            llm_summary = intent.plan_summary or None
            llm_steps = _extract_llm_steps(
                payload,
                intent,
                video_id=request.video_id,
                whitelist_profile_id=request.whitelist_profile_id,
            )

    execute = bool(request.execute) and not intent.plan_only
    steps = llm_steps or build_steps(
        intent,
        video_id=request.video_id,
        whitelist_profile_id=request.whitelist_profile_id,
    )
    plan_summary = llm_summary or build_plan_summary(
        intent,
        video_id=request.video_id,
        whitelist_profile_id=request.whitelist_profile_id,
        execute=execute,
    )
    if not execute and "仅" not in plan_summary and "计划" not in plan_summary:
        plan_summary += "（仅生成执行计划，暂不执行）"
    return PlanOutput(
        plan_summary=plan_summary,
        steps=steps,
        intent=intent,
        execute=execute,
    )
