"""Run on the actual host using the portable runtime, without model downloads."""
import platform

from orchestration import system_tools
from orchestration.executor import Executor


def test_native_diagnostics_and_interpreter(tmp_path):
    executor = Executor(tmp_path)
    assert platform.system() in system_tools.collect("overview", executor)
    assert "GiB RAM" in system_tools.collect("memory", executor)
    assert "GiB free" in system_tools.collect("disk", executor)
    result = executor.run_python("print(6 * 7)")
    assert result.ok and result.combined() == "42"


def test_native_timeout_recovers(tmp_path):
    executor = Executor(tmp_path)
    result = executor.run_python("import time; time.sleep(4)", timeout_s=1)
    assert result.timed_out and not result.ok
    assert executor.run_python("print('recovered')").combined() == "recovered"
