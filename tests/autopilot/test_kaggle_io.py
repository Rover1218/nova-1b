from __future__ import annotations

import pytest

from autopilot.kaggle_io import KaggleCli, KaggleError, parse_pushed_version, parse_status


@pytest.mark.parametrize(("word", "status"), [
    ("QUEUED", "queued"), ("RUNNING", "running"), ("COMPLETE", "complete"), ("ERROR", "error"),
    ("CANCEL_REQUESTED", "cancelled"), ("CANCEL_ACKNOWLEDGED", "cancelled"), ("SOMETHING", "unknown"),
])
def test_statuses_are_read_from_the_cli_text(word, status):
    assert parse_status(f'your-kaggle-name/x has status "KernelWorkerStatus.{word}"') == status


def test_a_push_reports_its_version_and_a_failed_push_is_an_error():
    assert parse_pushed_version("Kernel version 7 successfully pushed.  Please check progress at …") == 7
    with pytest.raises(KaggleError, match="push failed"):
        parse_pushed_version("409 Conflict")


class Recorder:
    def __init__(self, outputs):
        self.calls, self.outputs = [], list(outputs)

    def __call__(self, args):
        self.calls.append(list(args))
        return self.outputs.pop(0)


def test_commands_name_the_owner_and_download_only_matching_files(tmp_path):
    run = Recorder([(0, 'u/j has status "KernelWorkerStatus.RUNNING"'), (0, "Kernel version 3 successfully pushed."),
                    (0, "Output file downloaded")])
    kaggle = KaggleCli("u", exe="kaggle", run=run)
    assert kaggle.status("j") == "running"
    assert kaggle.push(tmp_path) == 3
    kaggle.download("j", tmp_path / "d", r"\.log$")
    assert run.calls == [["kaggle", "kernels", "status", "u/j"], ["kaggle", "kernels", "push", "-p", str(tmp_path)],
                         ["kaggle", "kernels", "output", "u/j", "-p", str(tmp_path / "d"), "--force",
                          "--file-pattern", r"\.log$"]]


def test_a_failing_command_raises_with_its_output():
    with pytest.raises(KaggleError, match="401"):
        KaggleCli("u", run=Recorder([(1, "401 Unauthorized")])).status("j")


def test_dataset_files_give_size_and_creation_time():
    listing = ("name                             size  creationDate\n"
               "------------------------------  -----  --------------------------\n"
               "llmdata-0.1.0-py3-none-any.whl  90722  2026-10-15 13:13:27.329000\n")
    kaggle = KaggleCli("u", run=Recorder([(0, listing), (0, listing)]))
    assert kaggle.dataset_file("llmdata-code", "llmdata-0.1.0-py3-none-any.whl") == (90722,
                                                                                     "2026-10-15 13:13:27.329000")
    assert kaggle.dataset_file("llmdata-code", "other.whl") is None


def test_a_job_that_was_never_pushed_reads_as_missing_not_as_an_error():
    # What Kaggle 2.2.4 prints for a slug that does not exist yet (seen for nova-train-a on 2026-10-16).
    never = (1, "Cannot access kernel 'u/nova-train-a' (Permission 'kernels.get' was denied). The most likely cause "
                "is a wrong kernel slug.")
    assert KaggleCli("u", run=Recorder([never])).status("nova-train-a") == "missing"
    with pytest.raises(KaggleError, match="401"):
        KaggleCli("u", run=Recorder([(1, "401 Unauthorized")])).status("j")
