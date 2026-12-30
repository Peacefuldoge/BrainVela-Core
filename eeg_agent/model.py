"""vLLM OpenAI-compatible Qwen model adapter. No cloud/model token needed."""
from __future__ import annotations
import json
from typing import Any
from pydantic import ValidationError
from .config import setting
from .execution import parse_plan

SYSTEM = ('You are an EEG research workflow orchestrator. Do not diagnose disease. '
          'Scientific numbers must come from tools. Never invent channel data, '
          'never propose arbitrary code or shell commands. Use tools only. '
          'Prefer inspect_eeg, preprocess_eeg, analyze_spectrum, '
          'assess_eeg_quality, propose_preprocessing, validate_eeg, batch_preprocess, compare_eeg_quality, inspect_output_metadata, analyze_connectivity, extract_features, visualize_eeg. '
          'When given an input path use the reference $input. '
          'For FFT, STFT, wavelet transforms, EMD variants, Hilbert or Hilbert-Huang use transform_eeg '
          'on $input directly unless preprocessing was requested. Use method=morlet for Morlet time-frequency, '
          'wpd for wavelet packets, hht for Hilbert-Huang. Compare by running each requested method/channel '
          'on matched intervals then compare_transforms with left=$E1.transform_ref and right=$E2.transform_ref. '
          'Report actual interval, units and limitations. '
          'transform_npz contains coefficients, never feed it to an EEG tool. '
          'For uncalibrated *_still.txt use transform_eeg directly with start_sample and sample_count, '
          'window_samples (STFT) and fmin_cps/fmax_cps where applicable. Report counts and cycles/sample only. '
          'In plans use $E#.output_npz with depends_on, reserving $latest_npz for sequential ReAct; extract_features works only on EEG-window NPZ and returns feature NPZ (not EEG). '
          'If data is already a preprocessed 3D NPZ, skip preprocessing. '
          'When lookup_eeg_evidence is available, you may retrieve EEG guidelines or literature excerpts and cite them as [S1], [S2] in explanations. '
          'Ask for human review when interpolation or ICA assumptions are unclear.')

def extract_json(text: str) -> dict:
    text=text.strip()
    if text.startswith('```'):
        lines=text.splitlines()
        if len(lines)>=3 and lines[-1].strip()=='```':
            text='\n'.join(lines[1:-1]).strip()
    try:
        obj=json.loads(text)
    except json.JSONDecodeError:
        start=text.find('{'); end=text.rfind('}')
        if start<0 or end<=start:
            raise ValueError('Model did not return a JSON object')
        obj=json.loads(text[start:end+1])
    if not isinstance(obj,dict):
        raise ValueError('Model returned non-object JSON')
    return obj

def _summary_message(payload, budget=25000):
    """Keep late comparisons visible when many transform reports share a run."""

    def encode(value):
        return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))

    text = encode(payload)
    if len(text) <= budget:
        return text
    evidence = payload.get("evidence") or {}
    if not any(isinstance(r, dict) and "transform_ref" in r for r in evidence.values()):
        return text[:budget]
    # Every successful result is already in evidence. Do not repeat file
    # digests, coefficient descriptions or parameters in the trace.
    trace = [
        {key: step[key] for key in ("step", "tool", "status", "error") if key in step}
        for step in payload["trace"]
    ]
    keep = (
        "method",
        "channel",
        "kind",
        "window",
        "start_sample",
        "n_samples",
        "start_sec",
        "duration_sec",
        "sfreq",
        "detrend",
        "source_unit",
        "unit_assumed",
        "summary",
        "warnings",
        "summary_json",
    )
    brief = {
        k: (
            {field: row[field] for field in keep if field in row}
            if isinstance(row, dict) and "transform_ref" in row
            else row
        )
        for k, row in evidence.items()
    }
    reduced = {**payload, "trace": trace, "evidence": brief}
    text = encode(reduced)
    if len(text) <= budget:
        return text
    # Leave a valid, explicit omission for oversized mixed-tool outputs.
    # Preserve IDs and comparison metrics in preference to long payloads.
    reduced["task"] = str(payload["task"])[-4000:]
    reduced["trace"] = [{"tool": s.get("tool"), "status": s.get("status")} for s in trace]
    reduced["error"] = str(payload["error"])[:1000] if payload["error"] else None
    omitted = {"omitted": "Details exceed the summary limit. Check the local tool result."}
    for k in sorted(
        brief,
        key=lambda k: (
            isinstance(brief[k], dict) and "metrics" in brief[k],
            -len(encode(brief[k])),
        ),
    ):
        text = encode(reduced)
        if len(text) <= budget:
            return text
        if len(encode(brief[k])) > len(encode(omitted)):
            brief[k] = omitted
    return encode(reduced)


class QwenModel:
    def __init__(self, chat=None, *, base_url=None,model=None,api_key=None):
        if chat is None:
            from langchain_openai import ChatOpenAI
            self.chat=ChatOpenAI(
                model=model or setting('EEG_LLM_MODEL','qwen3-8b'),
                base_url=base_url or setting('EEG_LLM_BASE_URL','http://localhost:8000/v1'),
                api_key=api_key or setting('EEG_LLM_API_KEY','EMPTY'),
                temperature=0,max_retries=1,timeout=180,
            )
        else:
            self.chat=chat

    def plan(self, state:dict, tools, *, rewoo:bool=False, replanning:bool=False):
        from langchain_core.messages import SystemMessage,HumanMessage
        catalog=[{'tool':s.name,'purpose':s.description,'input_schema':s.args.model_json_schema()}
                 for s in tools.registry.values()]
        extra='ReWOO: define a dependency DAG with depends_on; later steps can use $E1.output_npz.' if rewoo else 'Plan-and-Execute: list ordered steps, using depends_on and explicit $E#.output_npz after preprocessing.'
        if replanning:
            extra+=' Previous attempt failed. Produce a DIFFERENT safe plan; do not repeat the same failed step without changing parameters.'
        prompt={'task':state['task'],'input_file':state['input_path'],
                'available_tools':catalog,'completed_evidence':state.get('evidence',{}),'qc_summary':state.get('qc_summary',{}),
                'last_error':state.get('error'), 'active_plan_id':state.get('active_plan_id'),
                'prior_evidence_reuse':'Only explicit $P1:E1.field may reuse an older plan. Plain $E1.field always refers to the current plan.',
                'required_response':{'steps':[{'id':'E1','tool':'inspect_eeg','args':{'source':'$input'},'depends_on':[]}]},
                'instructions':extra+' Output valid JSON only, 1-12 steps. No markdown. '
                          'Use $input or explicit $E#.field references with depends_on in planned DAGs.'}
        msg=self.chat.invoke([SystemMessage(content=SYSTEM),HumanMessage(content=json.dumps(prompt,ensure_ascii=False,default=str))])
        return parse_plan(extract_json(str(msg.content)), allowed_tools=set(tools.registry))

    def react(self, messages:list, tool_schemas:list):
        # Tool-call parser happens in vLLM; LangChain passes OpenAI-compatible tools.
        return self.chat.bind_tools(tool_schemas).invoke(messages)

    def summarize(self, state:dict):
        from langchain_core.messages import SystemMessage,HumanMessage
        payload={'task':state['task'],'status':state.get('status','complete'),
                 'error':state.get('error'),'evidence':state.get('evidence',{}),
                 'trace':state.get('trace',[])[-8:]}
        msg=self.chat.invoke([SystemMessage(content=SYSTEM+' Summarize verified results with file locations; explicitly mention failures and uncertainties. Do not claim diagnosis.'),
                              HumanMessage(content=_summary_message(payload))])
        return str(msg.content)
