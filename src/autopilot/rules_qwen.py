"""Qwen distillation rules: writing sessions (GPU), checking sessions (CPU) and the final data job."""
from __future__ import annotations

from dataclasses import dataclass, replace

from autopilot.config import QwenSettings
from autopilot.decision import Decision, Notice
from autopilot.observe import CheckReport, GenSession
from autopilot.state import LoopState, Pending

GEN_PARTNER = {"llm-distill-gen-a": "llm-distill-gen-b", "llm-distill-gen-b": "llm-distill-gen-a"}
VERIFY_START = "llm-distill-verify-a-start"
VERIFY_PARTNER = {"llm-distill-verify-a": "llm-distill-verify-b", "llm-distill-verify-b": "llm-distill-verify-a"}
FINAL = "llm-sft-qwen"
CONTINUE = "qwen-continue"
ANSWERS_BAD = ("Most checked answers failed, in every language and in chat, so Qwen's answers themselves look "
               "wrong (a software or model change on Kaggle is the usual cause). Writing stops after the session "
               "that is running, so no GPU time is spent on bad answers. Answers already written are kept.\n\n")
CHECKER_SIDE = ("All answers in these languages failed while the others look normal. That is usually the checker "
                "(a compiler that did not install on Kaggle), not Qwen. **Writing continues**; these answers can be "
                "checked again after the fix with **qwen-recheck**.\n\n")
SHARE_OFF = "The code/chat mix of kept answers drifted outside the planned range. Nothing was paused.\n\n"
APPROVE_HELP = ("The Qwen data is built. Read the 20 answers below as a user would.\n\n"
                "**Approve** (Actions → Autopilot → Run workflow → **qwen-approve-data**) if most of them (about 15 or "
                "more) are correct and helpful. Chat fine-tuning then starts by itself once pretraining has finished."
                "\n\n**Do not approve** if the same problem shows up in 3 or more answers: wrong facts, answers cut off "
                "or repeating themselves, the wrong language, an answer calling itself Qwen or naming Alibaba, or code "
                "outside a code block. Then either paste this issue into an AI assistant with README.md (most such "
                "problems are fixed by a stricter filter and a CPU-only rebuild of llm-sft-qwen, then 20 new answers "
                "to read), or fine-tune without the Qwen data: **fine-tuning-without-qwen**.")


@dataclass(frozen=True)
class CheckOutcome:
    check: Decision
    write: LoopState


def _failed(loop: LoopState, status: str, what: str) -> Decision:
    failures, retry = loop.failures + 1, Pending(loop.folder or "")
    if failures == 1:
        return Decision(replace(loop, stage="ready", pending=retry, failures=failures),
                        note=f"{loop.job} ended with {status}; pushing it again once")
    reason = f"{loop.job} ended with {status} twice in a row"
    body = ("Kaggle stopped the job twice. This is usually Kaggle-side; nothing written so far is lost. Wait a few "
            "hours, then continue. If the log shows a Python error, it needs a code fix and a deploy.")
    return Decision(replace(loop, stage="paused", reason=reason, resume=retry, pending=None, failures=failures),
                    (Notice("alert", f"{what} paused: {reason}", body, CONTINUE),), f"paused: {reason}")


def _pause_write(loop: LoopState, reason: str, resume: Pending) -> Decision:
    return Decision(replace(loop, stage="paused", reason=reason, resume=resume, pending=None),
                    (Notice("alert", f"Qwen writing paused: {reason}", "Open the job's log on Kaggle.", CONTINUE),),
                    f"paused: {reason}")


def decide_write(loop: LoopState, status: str, gen: GenSession | None, cfg: QwenSettings) -> Decision:
    if status != "complete" and loop.stop_after:  # a stop or pause was asked for: no retry session
        note = f"{loop.job} ended with {status}"
        if loop.stop_after == "finish":
            return Decision(replace(loop, stage="finished", stop_after=None, pending=None),
                            note=note + "; writing finished as asked")
        return Decision(replace(loop, stage="paused", reason=loop.stop_after, resume=Pending(loop.folder or ""),
                                stop_after=None, pending=None), note=f"{note}; paused ({loop.stop_after})")
    if status != "complete":
        return _failed(loop, status, "Qwen writing")
    if gen is None:
        return _pause_write(loop, "the session finished without its result line", Pending(loop.folder or ""))
    if gen.generated == 0 and gen.shards_present < cfg.shards:
        return _pause_write(loop, "the session wrote no shard", Pending(loop.folder or ""))
    base = replace(loop, failures=0, last={"shards_present": gen.shards_present}, pending=None, reason=None)
    note = f"{loop.job}: {gen.generated} new shards, {gen.shards_present} of {cfg.shards} written"
    if gen.shards_present >= cfg.shards or loop.stop_after == "finish":
        return Decision(replace(base, stage="finished", stop_after=None), note=note + "; writing finished")
    nxt = Pending(GEN_PARTNER[loop.job or ""])
    if loop.stop_after:
        return Decision(replace(base, stage="paused", reason=loop.stop_after, resume=nxt, stop_after=None),
                        note=f"{note}; paused ({loop.stop_after})")
    if loop.variant == "probe":
        return Decision(replace(base, stage="hold", reason="probe written; waiting for its check", resume=nxt,
                                probe=False), note=note + "; the probe waits for its check")
    return Decision(replace(base, stage="ready", pending=nxt), note=note)


def pause_writing(write: LoopState, reason: str) -> LoopState:
    if write.stage == "waiting":
        return replace(write, stop_after=reason)
    if write.stage in ("ready", "hold"):
        return replace(write, stage="paused", reason=reason, resume=write.pending or write.resume, pending=None)
    return write


def table(report: CheckReport) -> str:
    lines = ["| Part | Kept | Checked | Rate | Main drop reasons |", "|---|---|---|---|---|"]
    for key in sorted(report.rows):
        kept, total = report.rows[key]
        top = sorted(report.reasons.get(key, {}).items(), key=lambda kv: -kv[1])[:3]
        rate = f"{kept / total:.0%}" if total else "-"
        lines.append(f"| {key} | {kept} | {total} | {rate} | {', '.join(f'{r} {n}' for r, n in top)} |")
    return "\n".join(lines)


def decide_check(check: LoopState, status: str, report: CheckReport | None, write: LoopState,
                 cfg: QwenSettings) -> CheckOutcome:
    if status != "complete" or report is None:
        return CheckOutcome(_failed(check, status if status != "complete" else "no summary", "Qwen checking"), write)
    if check.stop_after == "recheck":  # the owner asked for a fresh check while this one was running
        fresh = replace(check, stage="ready", pending=Pending(VERIFY_START), job=None, last=None, notes=(),
                        failures=0, reason=None, stop_after=None)
        return CheckOutcome(Decision(fresh, note=f"{check.job} finished; starting the requested re-check"), write)
    base = replace(check, stage="idle", failures=0, reason=None,
                   last={"checked_total": report.checked_total, "raw_total": report.raw_total})
    note = f"{check.job}: checked {report.checked_now} shards ({report.checked_total} of {report.raw_total})"
    chat, code, share = report.chat_kept, report.code_kept, report.code_share
    if ((chat is not None and chat < cfg.chat_kept_min)
            or (code is not None and not cfg.code_kept_min <= code <= cfg.code_kept_max)):
        notice = Notice("alert", "Qwen writing paused: the checked answers look wrong", ANSWERS_BAD + table(report),
                        CONTINUE)
        return CheckOutcome(Decision(base, (notice,), note + "; writing paused"),
                            pause_writing(write, "the checked answers look wrong"))
    notices, notes = [], list(check.notes)
    weak = [lang for lang in report.languages_below(cfg.language_kept_min, cfg.language_min_rows)
            if f"lang:{lang}" not in notes]
    if weak:
        notices.append(Notice("alert", f"Qwen checking: every {', '.join(weak)} answer failed",
                              CHECKER_SIDE + table(report), "deploy-qwen"))
        notes += [f"lang:{lang}" for lang in weak]
    if share is not None and not cfg.code_share_min <= share <= cfg.code_share_max and "share" not in notes:
        notices.append(Notice("warning", f"Qwen data: code is {share:.0%} of kept text "
                                         f"(planned {cfg.code_share_min:.0%}-{cfg.code_share_max:.0%})",
                              SHARE_OFF + table(report)))
        notes.append("share")
    new_write = write
    if write.stage == "hold" and report.checked_total >= (write.last or {}).get("shards_present", 0):
        new_write = replace(write, stage="ready", pending=write.resume, resume=None, reason=None)
        note += "; the probe passed, writing continues"
    return CheckOutcome(Decision(replace(base, notes=tuple(notes)), tuple(notices), note), new_write)


def next_check(check: LoopState, written: int) -> Decision:
    checked = (check.last or {}).get("checked_total", 0)
    if check.stage != "idle" or written <= checked:
        return Decision(check)
    folder = VERIFY_START if check.job is None else VERIFY_PARTNER[check.job]
    return Decision(replace(check, stage="ready", pending=Pending(folder)),
                    note=f"{written - checked} written shards wait for checking")


def next_final(final: LoopState, write: LoopState, check: LoopState) -> Decision:
    written = (write.last or {}).get("shards_present", 0)
    checked = (check.last or {}).get("checked_total", 0)
    if final.stage != "idle" or write.stage != "finished" or check.stage != "idle" or written == 0 or checked < written:
        return Decision(final)
    return Decision(replace(final, stage="ready", pending=Pending(FINAL)),
                    note=f"all {written} shards checked; building {FINAL}")


def decide_final(final: LoopState, status: str, samples: str | None) -> Decision:
    if status != "complete":
        return _failed(final, status, "Qwen final data")
    body = APPROVE_HELP + "\n\n" + (samples or "(samples.md was not found in the job's output)")
    return Decision(replace(final, stage="finished", failures=0),
                    (Notice("milestone", "Qwen data ready: please read 20 answers", body, "qwen-approve-data"),),
                    f"{FINAL} finished; waiting for the owner's approval")
