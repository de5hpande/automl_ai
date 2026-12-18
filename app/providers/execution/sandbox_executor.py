"""Run the approved synthetic signal demo locally or on a temporary InstaBox."""
import argparse
import json
import logging
import math
import os
import shlex
from typing import Protocol

from pydantic import ValidationError

from app.core.exceptions import MegagonError
from app.core.logger import configure_logging
from app.schemas.execution_schemas import Contract, Count, ExecutionResult, Strategy


logger = logging.getLogger("megagon.execution.sandbox")
SIGNAL = (2, 9, 3, 8, 4, 7, 1)


class SandboxError(MegagonError):
    code = "sandbox_error"


class PeakSummary(Contract):
    peaks: Count


class SandboxProvider(Protocol):
    def run_peak_demo(self) -> str: ...


def reference_count() -> int:
    return sum(left < center > right for left, center, right in
               zip(SIGNAL, SIGNAL[1:], SIGNAL[2:]))


def provider_error(stage: str, exc: Exception) -> SandboxError:
    details = [type(exc).__name__]
    for name in ("status", "code", "request_id"):
        value = getattr(exc, name, None)
        if value is not None:
            details.append(f"{name}={value}")
    return SandboxError(f"InstaBox {stage} failed ({', '.join(details)}).")


def check_access() -> None:
    from instabox import Client

    try:
        with Client() as client:
            client.machines.list()
    except Exception as exc:
        raise provider_error("list machines", exc) from exc
    print("Machine listing succeeded. Create, execution and deletion remain untested.")


class LocalMontyProvider:
    def run_peak_demo(self) -> str:
        return self.run_peaks(list(SIGNAL))

    def run_peaks(self, values: list[float]) -> str:
        """Execute the fixed peak-counting program on bounded numeric inputs."""
        from pydantic_monty import Monty

        if len(values) > 10_000 or any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in values
        ):
            raise SandboxError("Expected at most 10,000 finite numeric values.")

        script = """
peaks = 0
for i in range(1, len(values) - 1):
    if values[i-1] < values[i] > values[i+1]:
        peaks += 1
{"peaks": peaks}
"""
        limits = {"max_feed_duration_secs": 2.0, "max_memory": 32_000_000}
        with Monty(max_processes=1, request_timeout=5) as pool:
            with pool.checkout(limits=limits) as session:
                result = session.feed_run(script, inputs={"values": values})
        return json.dumps(result)


class InstaBoxProvider:
    def run_peak_demo(self) -> str:
        if not os.getenv("INSTABOX_API_KEY"):
            raise SandboxError("Set INSTABOX_API_KEY for live execution.")

        from instabox import Client
        from langchain_instabox import InstaboxSandbox

        script = f"""import json
values = {SIGNAL!r}
peaks = sum(values[i-1] < values[i] > values[i+1] for i in range(1, len(values)-1))
print(json.dumps({{"peaks": peaks}}))
"""
        with Client() as client:
            try:
                machine = client.machines.create(
                    template=os.getenv("INSTABOX_TEMPLATE", "agent-browser"),
                    delete_after_seconds=600, timeout=120
                )
            except Exception as exc:
                raise provider_error("create or wait for machine", exc) from exc
            try:
                box = InstaboxSandbox(client=client, machine=machine)
                response = box.execute("python3 -c " + shlex.quote(script), timeout=20)
                if response.exit_code != 0 or response.truncated:
                    raise SandboxError("Sandbox command failed or output was truncated.")
                return response.output
            except SandboxError:
                raise
            except Exception as exc:
                raise provider_error("execute", exc) from exc
            finally:
                try:
                    client.machines.delete(machine.id, confirm=machine.id)
                except Exception as exc:
                    raise SandboxError(
                        f"{provider_error('delete', exc)} Check machine {machine.id} in InstaBox."
                    ) from exc


def execute_demo(provider: SandboxProvider, allowed: frozenset[Strategy]) -> ExecutionResult:
    if Strategy.SANDBOX not in allowed:
        raise SandboxError("Sandbox execution is disabled.")
    try:
        raw = provider.run_peak_demo()
        summary = PeakSummary.model_validate_json(raw)
    except SandboxError:
        raise
    except ValidationError as exc:
        raise SandboxError("Invalid sandbox result.") from exc
    except Exception as exc:
        raise SandboxError(f"Provider error: {type(exc).__name__}") from exc

    if summary.peaks != reference_count():
        raise SandboxError("Peak count differs from the reference calculation.")
    return ExecutionResult(strategy=Strategy.SANDBOX, result=summary.model_dump())


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the synthetic peak-counting job.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check machine list permission only")
    modes.add_argument("--live", action="store_true", help="Create a temporary cloud machine")
    args = parser.parse_args()
    configure_logging()

    remote = args.live or args.check
    allowed = frozenset({Strategy.SANDBOX})
    try:
        if remote and os.getenv("MEGAGON_ALLOW_SANDBOX") != "1":
            raise SandboxError("Remote sandbox execution is disabled.")
        if args.check:
            check_access()
            return
        provider = InstaBoxProvider() if args.live else LocalMontyProvider()
        logger.info("Provider: %s", type(provider).__name__)
        result = execute_demo(provider, allowed)
    except SandboxError as exc:
        logger.error(str(exc), extra={"error_code": exc.code})
        raise SystemExit(1) from None
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
