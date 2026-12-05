"""CharLoRA composition from Wang et al., CharacterBot.

Pre-training uses one low-rank update B_pt @ A_pt.
Fine-tuning copies B_pt into a matrix B_i for each task and keeps A_pt shared.
A task step updates that task's B and the shared A. Other task matrices stay fixed.
This is the forward rule in section 4.3. It is not a single LoRA.
"""
from __future__ import annotations


def _zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0 for _ in range(cols)] for _ in range(rows)]


def _copy(matrix: list[list[float]]) -> list[list[float]]:
    return [row[:] for row in matrix]


def _matvec(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [sum(row[index] * vector[index] for index in range(len(vector))) for row in matrix]


def _outer(left: list[float], right: list[float]) -> list[list[float]]:
    return [[a * b for b in right] for a in left]


def _add(left: list[float], right: list[float]) -> list[float]:
    return [a + b for a, b in zip(left, right)]


def _scale_sub(matrix: list[list[float]], gradient: list[list[float]], step: float) -> list[list[float]]:
    return [[value - step * grad for value, grad in zip(row, grow)] for row, grow in zip(matrix, gradient)]


class CharLoRA:
    def __init__(self, hidden: int, width: int, rank: int, tasks: tuple[str, ...]):
        self.A = _zeros(rank, width)
        self.A[0][0] = 0.2
        pretrain = _zeros(hidden, rank)
        pretrain[0][0] = 0.3
        self.B = {task: _copy(pretrain) for task in tasks}

    def forward(self, task: str, base: list[list[float]], inputs: list[float]) -> list[float]:
        return _add(_matvec(base, inputs), _matvec(self.B[task], _matvec(self.A, inputs)))

    def task_step(self, task: str, inputs: list[float], grad_output: list[float], step_size: float) -> None:
        projected = _matvec(self.A, inputs)
        gradient_B = _outer(grad_output, projected)
        hidden_grad = _matvec([list(column) for column in zip(*self.B[task])], grad_output)
        gradient_A = _outer(hidden_grad, inputs)
        self.B[task] = _scale_sub(self.B[task], gradient_B, step_size)
        self.A = _scale_sub(self.A, gradient_A, step_size)


def _check() -> None:
    model = CharLoRA(hidden=4, width=6, rank=2, tasks=("apr", "opinion", "style"))
    before = {name: _copy(matrix) for name, matrix in model.B.items()}
    shared = _copy(model.A)
    base = [[1.0 if row == col else 0.0 for col in range(6)] for row in range(4)]
    inputs = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    opinion = model.forward("opinion", base, inputs)
    model.task_step("opinion", inputs, [1.0, 0.0, 0.0, 0.0], step_size=0.1)
    if model.B["apr"] != before["apr"] or model.B["style"] != before["style"]:
        raise SystemExit("an inactive task matrix changed")
    if model.B["opinion"] == before["opinion"]:
        raise SystemExit("opinion matrix did not change")
    if model.A == shared:
        raise SystemExit("shared A did not change")
    if model.forward("opinion", base, inputs) == opinion:
        raise SystemExit("opinion forward did not change")
    expected = _add(_matvec(base, inputs), _matvec(before["apr"], _matvec(model.A, inputs)))
    if model.forward("apr", base, inputs) != expected:
        raise SystemExit("APR forward is not the frozen B with the updated shared A")
    print("charlora composition check passed")


if __name__ == "__main__":
    _check()
