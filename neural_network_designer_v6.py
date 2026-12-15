"""
Interactive Neural Network Designer v5
--------------------------------------
A standalone Tkinter application for building, training, visualizing, saving,
and testing small fully connected neural networks.

Requirements:
    Python 3.10+
    numpy

Run:
    python neural_network_designer_v6.py
"""

from __future__ import annotations

import ast
import csv
import io
import json
import re
import math
import queue
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText


# ----------------------------- Neural network core -----------------------------


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -50.0, 50.0))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


ACTIVATIONS: dict[str, tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]] = {
    "ReLU": (lambda x: np.maximum(0.0, x), lambda x: (x > 0.0).astype(float)),
    "Tanh": (np.tanh, lambda x: 1.0 - np.tanh(x) ** 2),
    "Sigmoid": (sigmoid, lambda x: sigmoid(x) * (1.0 - sigmoid(x))),
}
OUTPUT_ACTIVATIONS = ("Linear", "Softmax")



def default_output_activation(task: str) -> str:
    return {
        "Regression": "Linear",
        "Function identification": "Linear",
        "Binary classification": "Linear",
        "Multiclass classification": "Softmax",
    }.get(task, "Linear")

SAFE_FUNCTIONS: dict[str, Callable] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "arcsin": np.arcsin,
    "arccos": np.arccos,
    "arctan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sign": np.sign,
    "floor": np.floor,
    "ceil": np.ceil,
    "minimum": np.minimum,
    "maximum": np.maximum,
}
SAFE_CONSTANTS = {"pi": np.pi, "e": np.e}
SAFE_BINARY_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)
SAFE_UNARY_OPERATORS = (ast.UAdd, ast.USub)
PARAMETER_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def compile_math_expression(expression: str, variable_names: set[str]):
    """Compile a small, NumPy-aware mathematical expression without exposing Python."""
    expression = expression.strip()
    if not expression:
        raise ValueError("The function expression is empty.")
    if len(expression) > 500:
        raise ValueError("The function expression is too long.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid function expression: {exc.msg}.") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > 120:
        raise ValueError("The function expression is too complex.")

    allowed_names = set(SAFE_FUNCTIONS) | set(SAFE_CONSTANTS) | set(variable_names)
    for node in nodes:
        if isinstance(node, ast.Expression | ast.Load | ast.Constant):
            continue
        if isinstance(node, ast.Name):
            if node.id not in allowed_names:
                raise ValueError(f"Unknown name '{node.id}' in the function expression.")
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCTIONS:
                raise ValueError("Only the listed mathematical functions may be called.")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in function expressions.")
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, SAFE_BINARY_OPERATORS):
                raise ValueError("That mathematical operator is not supported.")
            continue
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, SAFE_UNARY_OPERATORS):
                raise ValueError("That unary operator is not supported.")
            continue
        if isinstance(node, SAFE_BINARY_OPERATORS + SAFE_UNARY_OPERATORS):
            continue
        raise ValueError(f"Unsupported syntax in function expression: {type(node).__name__}.")

    return compile(tree, "<function expression>", "eval")


def evaluate_math_expression(expression: str, variables: dict[str, object]):
    code = compile_math_expression(expression, set(variables))
    environment = {**SAFE_FUNCTIONS, **SAFE_CONSTANTS, **variables}
    with np.errstate(all="ignore"):
        return eval(code, {"__builtins__": {}}, environment)


def parse_parameters(text: str) -> dict[str, float]:
    parameters: dict[str, float] = {}
    if not text.strip():
        return parameters

    for item in text.split(","):
        if "=" not in item:
            raise ValueError("Parameters must use the form name=value, separated by commas.")
        name, value_text = (part.strip() for part in item.split("=", 1))
        if not PARAMETER_NAME.fullmatch(name):
            raise ValueError(f"Invalid parameter name '{name}'.")
        if name in SAFE_FUNCTIONS or name in SAFE_CONSTANTS or name == "x":
            raise ValueError(f"'{name}' is reserved and cannot be used as a parameter name.")
        value = evaluate_math_expression(value_text, parameters)
        array = np.asarray(value, dtype=float)
        if array.size != 1 or not np.isfinite(array.item()):
            raise ValueError(f"Parameter '{name}' must evaluate to one finite number.")
        parameters[name] = float(array.item())
    return parameters


def parse_scalar_expression(text: str, parameters: dict[str, float] | None = None) -> float:
    value = evaluate_math_expression(text, parameters or {})
    array = np.asarray(value, dtype=float)
    if array.size != 1 or not np.isfinite(array.item()):
        raise ValueError(f"'{text}' must evaluate to one finite number.")
    return float(array.item())


@dataclass
class NetworkConfig:
    input_size: int
    hidden_sizes: list[int]
    output_size: int
    task: str
    hidden_activation: str
    output_activation: str
    seed: int = 42

    @property
    def layer_sizes(self) -> list[int]:
        return [self.input_size, *self.hidden_sizes, self.output_size]


@dataclass(frozen=True)
class TrainingSettings:
    """Training controls that may be replaced safely while the worker is paused."""

    epochs: int
    learning_rate: float
    batch_size: int
    validation_fraction: float


class TrainingControl:
    """Thread-safe holder for the current training settings."""

    def __init__(self, settings: TrainingSettings):
        self._settings = settings
        self._lock = threading.Lock()

    def snapshot(self) -> TrainingSettings:
        with self._lock:
            return self._settings

    def update(self, settings: TrainingSettings) -> TrainingSettings:
        with self._lock:
            self._settings = settings
            return self._settings


class MLP:
    """Small fully connected network trained with Adam."""

    def __init__(self, config: NetworkConfig):
        self.config = config
        rng = np.random.default_rng(config.seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []

        sizes = config.layer_sizes
        for layer_index, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            is_hidden = layer_index < len(sizes) - 2
            if is_hidden and config.hidden_activation == "ReLU":
                scale = math.sqrt(2.0 / fan_in)
            else:
                scale = math.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out), dtype=float))

        self.x_mean = np.zeros((1, config.input_size), dtype=float)
        self.x_std = np.ones((1, config.input_size), dtype=float)

    def _hidden(self, z: np.ndarray) -> np.ndarray:
        return ACTIVATIONS[self.config.hidden_activation][0](z)

    def _hidden_derivative(self, z: np.ndarray) -> np.ndarray:
        return ACTIVATIONS[self.config.hidden_activation][1](z)

    def _output(self, z: np.ndarray) -> np.ndarray:
        return z if self.config.output_activation == "Linear" else softmax(z)

    def forward(self, x: np.ndarray, cache: bool = False):
        activations = [x]
        preactivations = []

        a = x
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = a @ weight + bias
            preactivations.append(z)
            a = self._output(z) if index == len(self.weights) - 1 else self._hidden(z)
            activations.append(a)

        if cache:
            return a, activations, preactivations
        return a

    def loss(self, prediction: np.ndarray, target: np.ndarray) -> float:
        if self.config.task == "Multiclass classification" and self.config.output_activation == "Softmax":
            clipped = np.clip(prediction, 1e-9, 1.0)
            return float(-np.mean(np.sum(target * np.log(clipped), axis=1)))
        return float(np.mean((prediction - target) ** 2))

    def gradients(self, x: np.ndarray, target: np.ndarray):
        prediction, activations, preactivations = self.forward(x, cache=True)
        batch_size = x.shape[0]

        if self.config.task == "Multiclass classification" and self.config.output_activation == "Softmax":
            delta = (prediction - target) / batch_size
        else:
            upstream = 2.0 * (prediction - target) / prediction.size
            if self.config.output_activation == "Linear":
                delta = upstream
            else:
                projection = np.sum(upstream * prediction, axis=1, keepdims=True)
                delta = prediction * (upstream - projection)

        grad_w = [np.zeros_like(w) for w in self.weights]
        grad_b = [np.zeros_like(b) for b in self.biases]

        for layer in reversed(range(len(self.weights))):
            grad_w[layer] = activations[layer].T @ delta
            grad_b[layer] = np.sum(delta, axis=0, keepdims=True)
            if layer > 0:
                delta = (delta @ self.weights[layer].T) * self._hidden_derivative(
                    preactivations[layer - 1]
                )

        return grad_w, grad_b

    @staticmethod
    def _split_dataset(
        x: np.ndarray,
        y: np.ndarray,
        validation_fraction: float,
        split_order: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        validation_count = int(round(len(x) * validation_fraction))
        if validation_fraction > 0 and validation_count == 0:
            validation_count = 1
        validation_count = min(validation_count, len(x) - 1)

        val_indices = split_order[:validation_count]
        train_indices = split_order[validation_count:]
        x_val = x[val_indices] if validation_count else None
        y_val = y[val_indices] if validation_count else None
        return x[train_indices], y[train_indices], x_val, y_val

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        control: TrainingControl,
        run_event: threading.Event,
        stop_event: threading.Event,
        callback: Callable[[int, int, float, float | None], None],
        state_callback: Callable[[str, int], None],
    ) -> int:
        """Train with Adam while allowing safe pause/resume setting changes."""
        rng = np.random.default_rng(self.config.seed + 1)
        split_order = np.random.default_rng(self.config.seed + 2).permutation(len(x))
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        optimizer_step = 0
        completed_epochs = 0
        active_validation_fraction: float | None = None
        x_train = y_train = None
        x_val = y_val = None
        pause_announced = False

        def wait_until_running() -> bool:
            nonlocal pause_announced
            while not run_event.wait(0.05):
                if stop_event.is_set():
                    return False
                if not pause_announced:
                    state_callback("paused", completed_epochs)
                    pause_announced = True
            if pause_announced:
                state_callback("resumed", completed_epochs)
                pause_announced = False
            return not stop_event.is_set()

        while not stop_event.is_set():
            if not wait_until_running():
                break

            settings = control.snapshot()
            if completed_epochs >= settings.epochs:
                break

            if settings.validation_fraction != active_validation_fraction:
                x_train, y_train, x_val, y_val = self._split_dataset(
                    x, y, settings.validation_fraction, split_order
                )
                active_validation_fraction = settings.validation_fraction

            assert x_train is not None and y_train is not None
            order = rng.permutation(len(x_train))
            position = 0
            restart_epoch = False

            while position < len(x_train):
                if not wait_until_running():
                    break

                latest = control.snapshot()
                if completed_epochs >= latest.epochs:
                    break

                if latest.validation_fraction != active_validation_fraction:
                    x_train, y_train, x_val, y_val = self._split_dataset(
                        x, y, latest.validation_fraction, split_order
                    )
                    active_validation_fraction = latest.validation_fraction
                    restart_epoch = True
                    break

                batch_size = min(latest.batch_size, len(x_train) - position)
                indices = order[position : position + batch_size]
                position += batch_size
                grad_w, grad_b = self.gradients(x_train[indices], y_train[indices])
                optimizer_step += 1

                for i in range(len(self.weights)):
                    m_w[i] = beta1 * m_w[i] + (1.0 - beta1) * grad_w[i]
                    v_w[i] = beta2 * v_w[i] + (1.0 - beta2) * (grad_w[i] ** 2)
                    m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * grad_b[i]
                    v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (grad_b[i] ** 2)

                    m_w_hat = m_w[i] / (1.0 - beta1**optimizer_step)
                    v_w_hat = v_w[i] / (1.0 - beta2**optimizer_step)
                    m_b_hat = m_b[i] / (1.0 - beta1**optimizer_step)
                    v_b_hat = v_b[i] / (1.0 - beta2**optimizer_step)

                    self.weights[i] -= latest.learning_rate * m_w_hat / (np.sqrt(v_w_hat) + eps)
                    self.biases[i] -= latest.learning_rate * m_b_hat / (np.sqrt(v_b_hat) + eps)

            if stop_event.is_set() or completed_epochs >= control.snapshot().epochs:
                break
            if restart_epoch:
                continue

            completed_epochs += 1
            settings = control.snapshot()
            report_every = max(1, settings.epochs // 250)
            if completed_epochs == 1 or completed_epochs == settings.epochs or completed_epochs % report_every == 0:
                train_loss = self.loss(self.forward(x_train), y_train)
                val_loss = None
                if x_val is not None and y_val is not None and len(x_val):
                    val_loss = self.loss(self.forward(x_val), y_val)
                callback(completed_epochs, settings.epochs, train_loss, val_loss)

        return completed_epochs

    def predict(self, x: np.ndarray) -> np.ndarray:
        normalized = (x - self.x_mean) / self.x_std
        return self.forward(normalized)


# ------------------------------- Tkinter app ----------------------------------


class ToolTip:
    """Small hover tooltip used by the question-mark help labels."""

    def __init__(self, widget: tk.Widget, text: str, delay_ms: int = 450):
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id: str | None = None
        self._window: tk.Toplevel | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event=None):
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self):
        if self._after_id is not None:
            self.widget.after_cancel(self._after_id)
            self._after_id = None

    def _show(self):
        self._after_id = None
        if self._window is not None or not self.text:
            return
        window = tk.Toplevel(self.widget)
        window.wm_overrideredirect(True)
        try:
            window.attributes("-topmost", True)
        except tk.TclError:
            pass
        x = self.widget.winfo_rootx() + self.widget.winfo_width() + 8
        y = self.widget.winfo_rooty() + 2
        window.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            window,
            text=self.text,
            justify="left",
            wraplength=340,
            background="#fffbe6",
            foreground="#202124",
            relief="solid",
            borderwidth=1,
            padx=8,
            pady=6,
            font=("TkDefaultFont", 9),
        )
        label.pack()
        self._window = window

    def _hide(self, _event=None):
        self._cancel()
        if self._window is not None:
            self._window.destroy()
            self._window = None


class NeuralNetworkDesigner(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Interactive Neural Network Designer v6")
        self.geometry("1180x760")
        self.minsize(940, 650)
        self.fullscreen = False

        self.model: MLP | None = None
        self.training_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.run_event = threading.Event()
        self.training_control: TrainingControl | None = None
        self.training_sample_count = 0
        self.current_epoch = 0
        self.training_queue: queue.Queue = queue.Queue()
        self.train_history: list[tuple[int, float, float | None]] = []
        self.function_x: np.ndarray | None = None
        self.function_y_clean: np.ndarray | None = None
        self.function_y_train: np.ndarray | None = None

        self.parameters_available = False
        self.parameter_row_offset = 0
        self.parameter_column_offset = 0
        self.parameter_rows_per_page = 20
        self.parameter_columns_per_page = 12

        self._create_variables()
        self.task_var.trace_add("write", self._update_window_title)
        self._update_window_title()
        self._configure_style()
        self._build_interface()
        self.bind("<Escape>", self._exit_fullscreen)
        self.bind("<F11>", self._toggle_fullscreen)
        self.after_idle(self._enter_fullscreen)
        # Open the function workflow by default.
        self.function_example_var.set("Damped sine")
        self._load_function_example()
        self._build_network()
        self.after(100, self._poll_training_queue)

    def _create_variables(self):
        self.architecture_var = tk.StringVar(value="1, 32, 32, 1")
        self.task_var = tk.StringVar(value="Function identification")
        self.activation_var = tk.StringVar(value="Tanh")
        self.output_activation_var = tk.StringVar(value="Linear")
        self.seed_var = tk.StringVar(value="42")

        self.epochs_var = tk.StringVar(value="1500")
        self.learning_rate_var = tk.StringVar(value="0.005")
        self.batch_size_var = tk.StringVar(value="32")
        self.validation_var = tk.StringVar(value="0.2")
        self.normalize_var = tk.BooleanVar(value=True)

        self.sample_var = tk.StringVar(value="XOR")
        self.predict_input_var = tk.StringVar(value="0")

        self.function_expression_var = tk.StringVar(value="a * sin(b * x) + c")
        self.function_parameters_var = tk.StringVar(value="a=1, b=2, c=0")
        self.function_min_var = tk.StringVar(value="-pi")
        self.function_max_var = tk.StringVar(value="pi")
        self.function_samples_var = tk.StringVar(value="160")
        self.function_noise_var = tk.StringVar(value="0.0")
        self.function_example_var = tk.StringVar(value="Parametric sine")
        self.function_plot_status_var = tk.StringVar(value="Configure a function, then generate data or train.")
        self.status_var = tk.StringVar(value="Ready.")
        self.epoch_var = tk.StringVar(value="Epoch: —")
        self.loss_var = tk.StringVar(value="Loss: —")

        self.parameter_layer_var = tk.StringVar(value="")
        self.parameter_kind_var = tk.StringVar(value="Weights")
        self.parameter_summary_var = tk.StringVar(
            value="Train a network or load a saved model to inspect its parameters."
        )
        self.parameter_page_var = tk.StringVar(value="")

    def _configure_style(self):
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("TkDefaultFont", 13, "bold"))
        style.configure("Section.TLabel", font=("TkDefaultFont", 10, "bold"))
        style.configure("Accent.TButton", font=("TkDefaultFont", 10, "bold"))
        style.configure("Metric.TLabel", font=("TkDefaultFont", 10))

    def _build_interface(self):
        toolbar = ttk.Frame(self, padding=(10, 8))
        toolbar.pack(fill="x")

        ttk.Button(toolbar, text="Build network", command=self._build_network, style="Accent.TButton").pack(
            side="left", padx=(0, 6)
        )
        self.train_button = ttk.Button(toolbar, text="Train", command=self._start_training)
        self.train_button.pack(side="left", padx=6)
        self.pause_button = ttk.Button(
            toolbar, text="Pause", command=self._toggle_pause_training, state="disabled"
        )
        self.pause_button.pack(side="left", padx=6)
        self.stop_button = ttk.Button(toolbar, text="Stop", command=self._stop_training, state="disabled")
        self.stop_button.pack(side="left", padx=6)
        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=8)
        self.parameters_button = ttk.Button(
            toolbar,
            text="View parameters",
            command=self._show_parameters,
            state="disabled",
        )
        self.parameters_button.pack(side="left", padx=6)
        ttk.Button(toolbar, text="Save model", command=self._save_model).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Load model", command=self._load_model).pack(side="left", padx=6)

        ttk.Label(toolbar, textvariable=self.status_var).pack(side="right")

        main = ttk.Panedwindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        controls = ttk.Frame(main, padding=10)
        workspace = ttk.Frame(main)
        main.add(controls, weight=0)
        main.add(workspace, weight=1)

        self._build_controls(controls)
        self._build_workspace(workspace)

    def _help_label(self, parent, label: str, help_text: str):
        row = ttk.Frame(parent)
        row.pack(fill="x", anchor="w")
        ttk.Label(row, text=label).pack(side="left")
        help_label = ttk.Label(
            row,
            text="?",
            width=2,
            anchor="center",
            foreground="#2563eb",
            cursor="question_arrow",
        )
        help_label.pack(side="left", padx=(3, 0))
        ToolTip(help_label, help_text)
        return row

    def _labeled_entry(self, parent, label, variable, help_text):
        self._help_label(parent, label, help_text)
        entry = ttk.Entry(parent, textvariable=variable)
        entry.pack(fill="x", pady=(2, 7))
        return entry

    def _labeled_combobox(self, parent, label, variable, values, help_text, **kwargs):
        self._help_label(parent, label, help_text)
        combo = ttk.Combobox(
            parent,
            textvariable=variable,
            values=values,
            state="readonly",
            **kwargs,
        )
        combo.pack(fill="x", pady=(2, 7))
        return combo

    def _build_controls(self, parent):
        architecture = ttk.LabelFrame(parent, text="Architecture", padding=10)
        architecture.pack(fill="x", pady=(0, 10))

        self._labeled_entry(
            architecture,
            "Network architecture",
            self.architecture_var,
            "Enter two or more comma-separated positive integers. The first number is the input layer, "
            "the last is the output layer, and numbers in between are hidden layers. Each layer may contain "
            "1 to 512 neurons. Example: 1, 32, 32, 1.",
        )

        task_box = self._labeled_combobox(
            architecture,
            "Task",
            self.task_var,
            ["Regression", "Function identification", "Binary classification", "Multiclass classification"],
            "Select what the network should learn. Regression predicts numeric values; Function identification "
            "fits y=f(x); Binary classification uses one output; Multiclass classification requires at least two outputs.",
        )
        task_box.bind("<<ComboboxSelected>>", self._task_changed)

        self._labeled_combobox(
            architecture,
            "Hidden activation",
            self.activation_var,
            ["ReLU", "Tanh", "Sigmoid"],
            "Controls how every hidden layer transforms its weighted input. ReLU outputs max(0, x); Tanh "
            "outputs values from -1 to 1; Sigmoid outputs values from 0 to 1.",
        )

        self._labeled_combobox(
            architecture,
            "Output activation",
            self.output_activation_var,
            list(OUTPUT_ACTIVATIONS),
            "Linear leaves output values unrestricted and is valid for any output size. Softmax converts two or "
            "more outputs into probabilities that sum to 1, so it requires at least two output neurons.",
        )

        self._labeled_entry(
            architecture,
            "Random seed",
            self.seed_var,
            "An integer used to reproduce the same initial weights, data split, and generated noise. Any whole "
            "number accepted by Python is valid.",
        )

        training = ttk.LabelFrame(parent, text="Training", padding=10)
        training.pack(fill="x", pady=(0, 10))
        self._labeled_entry(
            training,
            "Epochs",
            self.epochs_var,
            "The target number of complete passes through the training set. Enter a whole number of 1 or greater. While paused, change this value and press Resume; lowering it to the completed epoch count ends training.",
        )
        self._labeled_entry(
            training,
            "Learning rate",
            self.learning_rate_var,
            "Controls the size of each Adam optimizer update. Enter a number greater than 0 and no greater than 1. Values around 0.001 to 0.02 are common starting points. Changes made while paused take effect when you press Resume.",
        )
        self._labeled_entry(
            training,
            "Batch size",
            self.batch_size_var,
            "The number of rows used for each weight update. Enter a whole number of 1 or greater; oversized values are reduced automatically. Changes made while paused take effect when you press Resume.",
        )
        self._labeled_entry(
            training,
            "Validation fraction",
            self.validation_var,
            "The fraction of rows held out to estimate performance on unseen data. Enter a number from 0 up to, but not including, 0.9. Use 0 to disable validation. A paused change rebuilds the split when training resumes.",
        )

        normalize_row = ttk.Frame(training)
        normalize_row.pack(fill="x", pady=(2, 5))
        normalize_check = ttk.Checkbutton(
            normalize_row,
            text="Normalize input features",
            variable=self.normalize_var,
        )
        normalize_check.pack(side="left")
        normalize_help = ttk.Label(
            normalize_row, text="?", width=2, anchor="center", foreground="#2563eb", cursor="question_arrow"
        )
        normalize_help.pack(side="left", padx=(3, 0))
        ToolTip(
            normalize_help,
            "When enabled, each input feature is centered at zero and scaled by the full dataset standard deviation before training starts. This is usually helpful. It cannot be changed during an active training run.",
        )

        sample = ttk.LabelFrame(parent, text="Example datasets", padding=10)
        sample.pack(fill="x")
        self._labeled_combobox(
            sample,
            "Example",
            self.sample_var,
            ["XOR", "AND", "Sine wave", "Three-class blobs", "Function: damped sine"],
            "Loads a complete example configuration and dataset. Choose one of the listed examples, then press Load example.",
        )
        ttk.Button(sample, text="Load example", command=lambda: self._load_sample(self.sample_var.get())).pack(
            fill="x"
        )

    def _build_workspace(self, parent):
        notebook = ttk.Notebook(parent)
        notebook.pack(fill="both", expand=True)
        self.workspace_notebook = notebook

        network_tab = ttk.Frame(notebook, padding=10)
        data_tab = ttk.Frame(notebook, padding=10)
        training_tab = ttk.Frame(notebook, padding=10)
        parameters_tab = ttk.Frame(notebook, padding=10)
        function_tab = ttk.Frame(notebook, padding=10)
        prediction_tab = ttk.Frame(notebook, padding=10)
        self.parameters_tab = parameters_tab
        self.function_tab = function_tab

        notebook.add(network_tab, text="Network")
        notebook.add(data_tab, text="Training data")
        notebook.add(training_tab, text="Training curve")
        notebook.add(parameters_tab, text="Parameters")
        notebook.add(function_tab, text="Function fit")
        notebook.add(prediction_tab, text="Predict")

        self.network_canvas = tk.Canvas(
            network_tab,
            background="white",
            highlightthickness=1,
            highlightbackground="#cccccc",
        )
        self.network_canvas.pack(fill="both", expand=True)
        self.network_canvas.bind("<Configure>", lambda _event: self._draw_network())

        data_toolbar = ttk.Frame(data_tab)
        data_toolbar.pack(fill="x", pady=(0, 8))
        ttk.Button(data_toolbar, text="Import CSV", command=self._import_csv).pack(side="left", padx=(0, 6))
        ttk.Button(data_toolbar, text="Clear", command=lambda: self.data_text.delete("1.0", "end")).pack(
            side="left"
        )
        data_help_mark = ttk.Label(
            data_toolbar, text="?", width=2, anchor="center", foreground="#2563eb", cursor="question_arrow"
        )
        data_help_mark.pack(side="right", padx=(4, 0))
        ToolTip(
            data_help_mark,
            "Enter one comma-separated training example per line. Input values come first, followed by target values. "
            "Multiclass targets may be a zero-based class index or one-hot values. Every cell must be numeric.",
        )
        self.data_help = ttk.Label(
            data_toolbar,
            text="Rows are comma-separated. Put inputs first, then targets.",
        )
        self.data_help.pack(side="right")

        self.data_text = ScrolledText(data_tab, wrap="none", undo=True, font=("TkFixedFont", 10))
        self.data_text.pack(fill="both", expand=True)

        metrics = ttk.Frame(training_tab)
        metrics.pack(fill="x", pady=(0, 8))
        ttk.Label(metrics, textvariable=self.epoch_var, style="Metric.TLabel").pack(side="left", padx=(0, 24))
        ttk.Label(metrics, textvariable=self.loss_var, style="Metric.TLabel").pack(side="left")

        self.loss_canvas = tk.Canvas(
            training_tab,
            background="white",
            height=450,
            highlightthickness=1,
            highlightbackground="#cccccc",
        )
        self.loss_canvas.pack(fill="both", expand=True)
        self.loss_canvas.bind("<Configure>", lambda _event: self._draw_loss_curve())

        parameter_controls = ttk.LabelFrame(parameters_tab, text="Parameter viewer", padding=10)
        parameter_controls.pack(fill="x", pady=(0, 8))

        parameter_selectors = ttk.Frame(parameter_controls)
        parameter_selectors.pack(fill="x")

        layer_group = ttk.Frame(parameter_selectors)
        layer_group.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._help_label(
            layer_group,
            "Connection",
            "Choose the pair of adjacent layers whose trainable parameters you want to inspect. "
            "Each connection contains a weight matrix and one bias value for every neuron in the destination layer.",
        )
        self.parameter_layer_box = ttk.Combobox(
            layer_group,
            textvariable=self.parameter_layer_var,
            state="readonly",
        )
        self.parameter_layer_box.pack(fill="x", pady=(2, 0))
        self.parameter_layer_box.bind("<<ComboboxSelected>>", self._parameter_selection_changed)

        kind_group = ttk.Frame(parameter_selectors)
        kind_group.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._help_label(
            kind_group,
            "Parameter type",
            "Weights control the strength and sign of each source-to-destination connection. "
            "Biases shift each destination neuron's weighted input before its activation function is applied.",
        )
        self.parameter_kind_box = ttk.Combobox(
            kind_group,
            textvariable=self.parameter_kind_var,
            values=["Weights", "Biases"],
            state="readonly",
        )
        self.parameter_kind_box.pack(fill="x", pady=(2, 0))
        self.parameter_kind_box.bind("<<ComboboxSelected>>", self._parameter_selection_changed)

        ttk.Button(
            parameter_selectors,
            text="Refresh",
            command=self._refresh_parameter_view,
        ).pack(side="left", padx=(0, 6), pady=(20, 0))
        ttk.Button(
            parameter_selectors,
            text="Export all as CSV",
            command=self._export_parameters_csv,
        ).pack(side="left", pady=(20, 0))

        navigation = ttk.Frame(parameter_controls)
        navigation.pack(fill="x", pady=(8, 0))
        self.parameter_previous_rows_button = ttk.Button(
            navigation,
            text="◀ Previous rows",
            command=lambda: self._move_parameter_page(row_delta=-1),
        )
        self.parameter_previous_rows_button.pack(side="left", padx=(0, 5))
        self.parameter_next_rows_button = ttk.Button(
            navigation,
            text="Next rows ▶",
            command=lambda: self._move_parameter_page(row_delta=1),
        )
        self.parameter_next_rows_button.pack(side="left", padx=(0, 14))
        self.parameter_previous_columns_button = ttk.Button(
            navigation,
            text="◀ Previous columns",
            command=lambda: self._move_parameter_page(column_delta=-1),
        )
        self.parameter_previous_columns_button.pack(side="left", padx=(0, 5))
        self.parameter_next_columns_button = ttk.Button(
            navigation,
            text="Next columns ▶",
            command=lambda: self._move_parameter_page(column_delta=1),
        )
        self.parameter_next_columns_button.pack(side="left")
        ttk.Label(navigation, textvariable=self.parameter_page_var).pack(side="right")

        ttk.Label(
            parameters_tab,
            textvariable=self.parameter_summary_var,
            wraplength=950,
            justify="left",
        ).pack(fill="x", anchor="w", pady=(0, 8))

        parameter_table_frame = ttk.Frame(parameters_tab)
        parameter_table_frame.pack(fill="both", expand=True)

        self.parameter_tree = ttk.Treeview(parameter_table_frame, show="headings")
        parameter_vertical_scroll = ttk.Scrollbar(
            parameter_table_frame,
            orient="vertical",
            command=self.parameter_tree.yview,
        )
        parameter_horizontal_scroll = ttk.Scrollbar(
            parameter_table_frame,
            orient="horizontal",
            command=self.parameter_tree.xview,
        )
        self.parameter_tree.configure(
            yscrollcommand=parameter_vertical_scroll.set,
            xscrollcommand=parameter_horizontal_scroll.set,
        )
        self.parameter_tree.grid(row=0, column=0, sticky="nsew")
        parameter_vertical_scroll.grid(row=0, column=1, sticky="ns")
        parameter_horizontal_scroll.grid(row=1, column=0, sticky="ew")
        parameter_table_frame.rowconfigure(0, weight=1)
        parameter_table_frame.columnconfigure(0, weight=1)

        function_controls = ttk.LabelFrame(function_tab, text="Target function", padding=10)
        function_controls.pack(fill="x", pady=(0, 8))

        first_row = ttk.Frame(function_controls)
        first_row.pack(fill="x")
        expression_group = ttk.Frame(first_row)
        expression_group.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._labeled_entry(
            expression_group,
            "Expression in x",
            self.function_expression_var,
            "A mathematical expression using x and any named parameters. Valid functions include sin, cos, tan, "
            "exp, log, log10, sqrt, abs, tanh, minimum, and maximum. Constants pi and e are allowed.",
        )
        parameter_group = ttk.Frame(first_row)
        parameter_group.pack(side="left", fill="x", expand=True)
        self._labeled_entry(
            parameter_group,
            "Parameters (name=value)",
            self.function_parameters_var,
            "Optional comma-separated parameter assignments such as a=1, b=2. Names must begin with a letter or "
            "underscore and contain only letters, digits, or underscores. Each value must evaluate to one finite number.",
        )

        range_row = ttk.Frame(function_controls)
        range_row.pack(fill="x", pady=(2, 0))
        range_fields = [
            (
                "Range minimum",
                self.function_min_var,
                "The smallest x value used to generate samples. Enter one finite number or scalar expression such as -pi.",
            ),
            (
                "Range maximum",
                self.function_max_var,
                "The largest x value used to generate samples. It must evaluate to a finite number greater than the minimum.",
            ),
            (
                "Training samples",
                self.function_samples_var,
                "The number of evenly spaced x values generated across the range. Enter a whole number from 2 to 5000.",
            ),
            (
                "Noise standard deviation",
                self.function_noise_var,
                "Adds Gaussian noise to generated target values. Enter a finite number of 0 or greater; 0 creates noise-free data.",
            ),
        ]
        for index, (label, variable, help_text) in enumerate(range_fields):
            group = ttk.Frame(range_row)
            group.pack(side="left", fill="x", expand=True, padx=(0, 0 if index == len(range_fields) - 1 else 8))
            self._labeled_entry(group, label, variable, help_text)

        action_row = ttk.Frame(function_controls)
        action_row.pack(fill="x", pady=(5, 0))
        example_group = ttk.Frame(action_row)
        example_group.pack(side="left", padx=(0, 6))
        self._help_label(
            example_group,
            "Function example",
            "Choose one of the built-in function configurations, then press Load function example.",
        )
        ttk.Combobox(
            example_group,
            textvariable=self.function_example_var,
            values=["Parametric sine", "Damped sine", "Quadratic", "Gaussian", "Mixed frequencies"],
            state="readonly",
            width=22,
        ).pack(fill="x", pady=(2, 0))
        ttk.Button(action_row, text="Load function example", command=self._load_function_example).pack(
            side="left", padx=(0, 6), pady=(20, 0)
        )
        ttk.Button(action_row, text="Generate training data", command=self._generate_function_data_clicked).pack(
            side="left", pady=(20, 0)
        )
        ttk.Label(
            action_row,
            text="Allowed: sin, cos, tan, exp, log, sqrt, abs, tanh, min/max and constants pi, e",
            foreground="#666666",
        ).pack(side="right", pady=(20, 0))

        ttk.Label(function_tab, textvariable=self.function_plot_status_var).pack(anchor="w", pady=(0, 5))
        self.function_canvas = tk.Canvas(
            function_tab,
            background="white",
            height=390,
            highlightthickness=1,
            highlightbackground="#cccccc",
        )
        self.function_canvas.pack(fill="both", expand=True)
        self.function_canvas.bind("<Configure>", lambda _event: self._draw_function_plot())

        predict_box = ttk.LabelFrame(prediction_tab, text="Run one prediction", padding=14)
        predict_box.pack(fill="x")

        self._help_label(
            predict_box,
            "Input values",
            "Enter exactly one comma-separated numeric value for each input neuron in the network architecture. "
            "Example: a network beginning with 2 requires two values such as 0.5, -1.2.",
        )
        entry = ttk.Entry(predict_box, textvariable=self.predict_input_var)
        entry.pack(fill="x", pady=(3, 9))
        entry.bind("<Return>", lambda _event: self._predict())
        ttk.Button(predict_box, text="Predict", command=self._predict, style="Accent.TButton").pack(anchor="w")

        self.prediction_output = ScrolledText(
            prediction_tab,
            height=18,
            wrap="word",
            state="disabled",
            font=("TkFixedFont", 10),
        )
        self.prediction_output.pack(fill="both", expand=True, pady=(12, 0))

    # ---------------------------- Configuration --------------------------------

    def _update_window_title(self, *_args):
        task = self.task_var.get().strip() or "No task selected"
        self.title(f"Interactive Neural Network Designer v6 — {task}")

    def _enter_fullscreen(self):
        try:
            self.attributes("-fullscreen", True)
            self.fullscreen = True
        except tk.TclError:
            # Fallback for window managers that do not expose true fullscreen.
            try:
                self.state("zoomed")
            except tk.TclError:
                pass

    def _exit_fullscreen(self, _event=None):
        try:
            self.attributes("-fullscreen", False)
        except tk.TclError:
            pass
        self.fullscreen = False
        return "break"

    def _toggle_fullscreen(self, _event=None):
        try:
            self.fullscreen = not bool(self.attributes("-fullscreen"))
            self.attributes("-fullscreen", self.fullscreen)
        except tk.TclError:
            pass
        return "break"

    def _parse_architecture(self) -> list[int]:
        text = self.architecture_var.get().strip()
        if not text:
            raise ValueError("The network architecture is empty.")
        parts = [part.strip() for part in text.split(",")]
        if any(not part for part in parts):
            raise ValueError("Separate layer sizes with commas and do not leave empty entries.")
        try:
            sizes = [int(part) for part in parts]
        except ValueError as exc:
            raise ValueError("Every architecture value must be a whole number.") from exc
        if len(sizes) < 2:
            raise ValueError("The architecture needs at least an input layer and an output layer.")
        if len(sizes) > 22:
            raise ValueError("Architectures are limited to 22 layers in this educational app.")
        if any(size < 1 for size in sizes):
            raise ValueError("Every layer must contain at least one neuron.")
        if any(size > 512 for size in sizes):
            raise ValueError("Layer sizes above 512 are intentionally disabled in this educational app.")
        return sizes

    def _coerce_architecture_for_task(self, task: str):
        try:
            sizes = self._parse_architecture()
        except ValueError:
            sizes = {
                "Regression": [1, 24, 24, 1],
                "Function identification": [1, 32, 32, 1],
                "Binary classification": [2, 4, 4, 1],
                "Multiclass classification": [2, 12, 8, 3],
            }.get(task, [1, 8, 1])

        if task == "Function identification":
            hidden = sizes[1:-1] or [32, 32]
            sizes = [1, *hidden, 1]
        elif task == "Binary classification":
            sizes[-1] = 1
        elif task == "Multiclass classification" and sizes[-1] < 2:
            sizes[-1] = 3

        self.architecture_var.set(", ".join(str(size) for size in sizes))

    def _read_config(self) -> NetworkConfig:
        try:
            sizes = self._parse_architecture()
            input_size = sizes[0]
            hidden_sizes = sizes[1:-1]
            output_size = sizes[-1]
            seed = int(self.seed_var.get())

            task = self.task_var.get()
            if task == "Binary classification" and output_size != 1:
                raise ValueError("Binary classification requires an architecture ending in 1.")
            if task == "Multiclass classification" and output_size < 2:
                raise ValueError("Multiclass classification requires an architecture ending in at least 2.")
            if task == "Function identification" and (input_size != 1 or output_size != 1):
                raise ValueError("Function identification requires an architecture beginning and ending in 1.")

            output_activation = self.output_activation_var.get()
            if output_activation not in OUTPUT_ACTIVATIONS:
                raise ValueError("Select Linear or Softmax as the output activation.")
            if output_activation == "Softmax" and output_size < 2:
                raise ValueError("Softmax requires at least two output neurons.")

            return NetworkConfig(
                input_size=input_size,
                hidden_sizes=hidden_sizes,
                output_size=output_size,
                task=task,
                hidden_activation=self.activation_var.get(),
                output_activation=output_activation,
                seed=seed,
            )
        except ValueError as exc:
            raise ValueError(f"Invalid network configuration: {exc}") from exc

    def _build_network(self):
        try:
            config = self._read_config()
            self.model = MLP(config)
            self._set_parameters_available(False)
            self.train_history.clear()
            self._draw_network()
            self._draw_loss_curve()
            self._draw_function_plot()
            self.epoch_var.set("Epoch: —")
            self.loss_var.set("Loss: —")
            self.status_var.set(
                f"Built {len(config.layer_sizes)}-layer network "
                f"({len(config.layer_sizes) - 1} trainable connections; "
                f"{sum(w.size + b.size for w, b in zip(self.model.weights, self.model.biases)):,} parameters)."
            )
        except Exception as exc:
            messagebox.showerror("Cannot build network", str(exc))

    def _task_changed(self, _event=None):
        task = self.task_var.get()
        self.output_activation_var.set(default_output_activation(task))
        self._coerce_architecture_for_task(task)
        if task == "Function identification":
            self.workspace_notebook.select(self.function_tab)
        self._update_data_help()
        self._draw_function_plot()

    def _update_data_help(self):
        if self.task_var.get() == "Multiclass classification":
            text = "Inputs first, then one class index or one-hot target values."
        elif self.task_var.get() == "Function identification":
            text = "Generated rows contain x first and f(x) second; they may still be edited manually."
        else:
            text = "Inputs first, then target values."
        self.data_help.configure(text=text)

    # ------------------------------- Data ---------------------------------------

    def _read_function_spec(self) -> tuple[str, dict[str, float], float, float, int, float]:
        expression = self.function_expression_var.get().strip()
        parameters = parse_parameters(self.function_parameters_var.get())
        minimum = parse_scalar_expression(self.function_min_var.get(), parameters)
        maximum = parse_scalar_expression(self.function_max_var.get(), parameters)
        samples = int(self.function_samples_var.get())
        noise = float(self.function_noise_var.get())

        if maximum <= minimum:
            raise ValueError("The range maximum must be greater than the minimum.")
        if not 2 <= samples <= 5000:
            raise ValueError("Training samples must be between 2 and 5000.")
        if noise < 0 or not np.isfinite(noise):
            raise ValueError("Noise standard deviation must be a finite, nonnegative number.")

        compile_math_expression(expression, {"x", *parameters})
        return expression, parameters, minimum, maximum, samples, noise

    def _evaluate_target_function(
        self, x: np.ndarray, expression: str | None = None, parameters: dict[str, float] | None = None
    ) -> np.ndarray:
        if expression is None or parameters is None:
            expression, parameters, *_ = self._read_function_spec()
        value = evaluate_math_expression(expression, {"x": x, **parameters})
        y = np.asarray(value, dtype=float)
        if y.ndim == 0:
            y = np.full_like(x, float(y))
        else:
            try:
                y = np.broadcast_to(y, x.shape).astype(float, copy=False)
            except ValueError as exc:
                raise ValueError("The function result could not be matched to the selected x range.") from exc
        if not np.all(np.isfinite(y)):
            raise ValueError("The function produces NaN or infinite values over the selected range.")
        return y

    def _generate_function_data(self, update_editor: bool = True) -> tuple[np.ndarray, np.ndarray]:
        expression, parameters, minimum, maximum, samples, noise = self._read_function_spec()
        x_values = np.linspace(minimum, maximum, samples, dtype=float)
        y_clean = self._evaluate_target_function(x_values, expression, parameters)
        rng = np.random.default_rng(int(self.seed_var.get()) + 10)
        y_train = y_clean.copy()
        if noise > 0:
            y_train = y_train + rng.normal(0.0, noise, size=y_train.shape)

        self.function_x = x_values
        self.function_y_clean = y_clean
        self.function_y_train = y_train

        x = x_values.reshape(-1, 1)
        y = y_train.reshape(-1, 1)
        if update_editor:
            output = io.StringIO()
            writer = csv.writer(output, lineterminator="\n")
            writer.writerows(zip(x_values, y_train))
            self.data_text.delete("1.0", "end")
            self.data_text.insert("1.0", output.getvalue())
        return x, y

    def _generate_function_data_clicked(self):
        try:
            if self.task_var.get() != "Function identification":
                self.task_var.set("Function identification")
                self._task_changed()
            x, _ = self._generate_function_data(update_editor=True)
            self._draw_function_plot()
            self.status_var.set(f"Generated {len(x)} function samples.")
        except Exception as exc:
            messagebox.showerror("Could not generate function data", str(exc))

    def _load_function_example(self):
        examples = {
            "Parametric sine": ("a * sin(b * x) + c", "a=1, b=2, c=0", "-pi", "pi"),
            "Damped sine": ("a * exp(-d * abs(x)) * sin(b * x)", "a=1, d=0.25, b=3", "-2*pi", "2*pi"),
            "Quadratic": ("a * x**2 + b * x + c", "a=0.5, b=-1, c=0.25", "-3", "3"),
            "Gaussian": ("a * exp(-((x-mu)**2) / (2*sigma**2))", "a=1, mu=0, sigma=0.8", "-3", "3"),
            "Mixed frequencies": ("a * sin(x) + b * cos(3*x)", "a=1, b=0.35", "-2*pi", "2*pi"),
        }
        expression, parameters, minimum, maximum = examples[self.function_example_var.get()]
        self.function_expression_var.set(expression)
        self.function_parameters_var.set(parameters)
        self.function_min_var.set(minimum)
        self.function_max_var.set(maximum)
        if self.task_var.get() != "Function identification":
            self.task_var.set("Function identification")
            self._task_changed()
        self.workspace_notebook.select(self.function_tab)
        self._generate_function_data_clicked()

    def _parse_data(self) -> tuple[np.ndarray, np.ndarray]:
        config = self._read_config()
        if config.task == "Function identification":
            return self._generate_function_data(update_editor=True)
        text = self.data_text.get("1.0", "end").strip()
        if not text:
            raise ValueError("The training-data editor is empty.")

        rows: list[list[float]] = []
        reader = csv.reader(io.StringIO(text))
        for line_number, row in enumerate(reader, start=1):
            if not row or not any(cell.strip() for cell in row):
                continue
            if row[0].strip().startswith("#"):
                continue
            try:
                rows.append([float(cell.strip()) for cell in row])
            except ValueError as exc:
                raise ValueError(f"Line {line_number} contains a non-numeric value.") from exc

        if len(rows) < 2:
            raise ValueError("Provide at least two training rows.")

        if config.task == "Multiclass classification":
            allowed = {config.input_size + 1, config.input_size + config.output_size}
            bad = [len(row) for row in rows if len(row) not in allowed]
            if bad:
                raise ValueError(
                    f"Multiclass rows need {config.input_size + 1} columns "
                    f"(class index) or {config.input_size + config.output_size} columns (one-hot)."
                )

            x = np.array([row[: config.input_size] for row in rows], dtype=float)
            target_rows = [row[config.input_size :] for row in rows]
            y = np.zeros((len(rows), config.output_size), dtype=float)

            for i, target in enumerate(target_rows):
                if len(target) == 1:
                    label = int(target[0])
                    if target[0] != label or not 0 <= label < config.output_size:
                        raise ValueError(
                            f"Row {i + 1} has invalid class {target[0]}; use an integer from "
                            f"0 to {config.output_size - 1}."
                        )
                    y[i, label] = 1.0
                else:
                    target_array = np.asarray(target, dtype=float)
                    if np.any(target_array < 0) or not np.isclose(np.sum(target_array), 1.0, atol=1e-5):
                        raise ValueError(f"Row {i + 1} has an invalid one-hot/probability target.")
                    y[i] = target_array
        else:
            required = config.input_size + config.output_size
            for index, row in enumerate(rows, start=1):
                if len(row) != required:
                    raise ValueError(f"Line {index} needs exactly {required} columns.")
            array = np.asarray(rows, dtype=float)
            x = array[:, : config.input_size]
            y = array[:, config.input_size :]

            if config.task == "Binary classification" and (
                np.any(y < 0.0) or np.any(y > 1.0)
            ):
                raise ValueError("Binary targets must lie between 0 and 1.")

        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("Data contains NaN or infinite values.")
        return x, y

    def _load_sample(self, name: str):
        rng = np.random.default_rng(7)

        if name == "XOR":
            self.architecture_var.set("2, 4, 4, 1")
            self.task_var.set("Binary classification")
            self.activation_var.set("Tanh")
            self.output_activation_var.set("Linear")
            self.epochs_var.set("1500")
            self.learning_rate_var.set("0.01")
            self.batch_size_var.set("4")
            rows = [
                [0, 0, 0],
                [0, 1, 1],
                [1, 0, 1],
                [1, 1, 0],
            ]
            predict = "0, 1"

        elif name == "AND":
            self.architecture_var.set("2, 3, 1")
            self.task_var.set("Binary classification")
            self.activation_var.set("Tanh")
            self.output_activation_var.set("Linear")
            self.epochs_var.set("600")
            self.learning_rate_var.set("0.02")
            self.batch_size_var.set("4")
            rows = [
                [0, 0, 0],
                [0, 1, 0],
                [1, 0, 0],
                [1, 1, 1],
            ]
            predict = "1, 1"

        elif name == "Function: damped sine":
            self.architecture_var.set("1, 32, 32, 1")
            self.task_var.set("Function identification")
            self.activation_var.set("Tanh")
            self.output_activation_var.set("Linear")
            self.epochs_var.set("1500")
            self.learning_rate_var.set("0.005")
            self.batch_size_var.set("32")
            self.validation_var.set("0.2")
            self.function_example_var.set("Damped sine")
            self._load_function_example()
            return

        elif name == "Sine wave":
            self.architecture_var.set("1, 24, 24, 1")
            self.task_var.set("Regression")
            self.activation_var.set("Tanh")
            self.output_activation_var.set("Linear")
            self.epochs_var.set("1200")
            self.learning_rate_var.set("0.005")
            self.batch_size_var.set("24")
            x = np.linspace(-math.pi, math.pi, 120)
            rows = [[float(value), float(math.sin(value))] for value in x]
            predict = "1.5708"

        else:
            self.architecture_var.set("2, 12, 8, 3")
            self.task_var.set("Multiclass classification")
            self.activation_var.set("ReLU")
            self.output_activation_var.set("Softmax")
            self.epochs_var.set("800")
            self.learning_rate_var.set("0.01")
            self.batch_size_var.set("24")
            centers = np.array([[-1.4, -0.8], [1.3, -0.7], [0.0, 1.4]])
            rows = []
            for class_index, center in enumerate(centers):
                points = rng.normal(center, 0.42, size=(55, 2))
                rows.extend([[float(p[0]), float(p[1]), class_index] for p in points])
            rng.shuffle(rows)
            predict = "0, 1.2"

        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerows(rows)
        self.data_text.delete("1.0", "end")
        self.data_text.insert("1.0", output.getvalue())
        self.predict_input_var.set(predict)
        self.validation_var.set("0.0" if name in {"XOR", "AND"} else "0.2")
        self._update_data_help()
        self.status_var.set(f"Loaded the {name} example dataset.")

    def _import_csv(self):
        filename = filedialog.askopenfilename(
            title="Import training data",
            filetypes=[("CSV files", "*.csv"), ("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not filename:
            return
        try:
            text = Path(filename).read_text(encoding="utf-8-sig")
            self.data_text.delete("1.0", "end")
            self.data_text.insert("1.0", text)
            self.status_var.set(f"Imported {Path(filename).name}.")
        except Exception as exc:
            messagebox.showerror("Could not import file", str(exc))

    # ------------------------------ Training ------------------------------------

    def _read_training_settings(self, sample_count: int) -> TrainingSettings:
        epochs = int(self.epochs_var.get())
        learning_rate = float(self.learning_rate_var.get())
        batch_size = int(self.batch_size_var.get())
        validation_fraction = float(self.validation_var.get())

        if epochs < 1:
            raise ValueError("Epochs must be at least 1.")
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("Learning rate must be greater than 0 and no more than 1.")
        if batch_size < 1:
            raise ValueError("Batch size must be at least 1.")
        if not 0.0 <= validation_fraction < 0.9:
            raise ValueError("Validation fraction must be between 0 and 0.9.")
        if sample_count < 2:
            raise ValueError("Training requires at least two rows.")

        return TrainingSettings(
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            validation_fraction=validation_fraction,
        )

    def _start_training(self):
        if self.training_thread and self.training_thread.is_alive():
            return

        try:
            config = self._read_config()
            x, y = self._parse_data()
            settings = self._read_training_settings(len(x))

            self.model = MLP(config)
            self._set_parameters_available(False)
            if self.normalize_var.get():
                mean = np.mean(x, axis=0, keepdims=True)
                std = np.std(x, axis=0, keepdims=True)
                std[std < 1e-12] = 1.0
                # Rounding can give a constant column a spread a little above that limit.
                std[np.min(x, axis=0, keepdims=True) == np.max(x, axis=0, keepdims=True)] = 1.0
                self.model.x_mean = mean
                self.model.x_std = std

            normalized_x = (x - self.model.x_mean) / self.model.x_std
            self.training_control = TrainingControl(settings)
            self.training_sample_count = len(x)
            self.current_epoch = 0
            self.train_history.clear()
            self.stop_event.clear()
            self.run_event.set()
            self.train_button.configure(state="disabled")
            self.pause_button.configure(state="normal", text="Pause")
            self.stop_button.configure(state="normal")
            self.status_var.set(f"Training on {len(x)} rows…")
            self._draw_network()
            self._draw_loss_curve()
            self._draw_function_plot()

            def callback(epoch, target_epochs, train_loss, val_loss):
                self.training_queue.put(("progress", epoch, target_epochs, train_loss, val_loss))

            def state_callback(state, epoch):
                self.training_queue.put(("state", state, epoch))

            def worker():
                try:
                    assert self.model is not None and self.training_control is not None
                    completed = self.model.fit(
                        x=normalized_x,
                        y=y,
                        control=self.training_control,
                        run_event=self.run_event,
                        stop_event=self.stop_event,
                        callback=callback,
                        state_callback=state_callback,
                    )
                    self.training_queue.put(("finished", self.stop_event.is_set(), completed))
                except Exception:
                    self.training_queue.put(("error", traceback.format_exc()))

            self.training_thread = threading.Thread(target=worker, daemon=True)
            self.training_thread.start()

        except Exception as exc:
            messagebox.showerror("Cannot start training", str(exc))

    def _toggle_pause_training(self):
        if not self.training_thread or not self.training_thread.is_alive():
            return

        if self.run_event.is_set():
            self.run_event.clear()
            self.pause_button.configure(text="Resume")
            self.status_var.set("Pausing after the current batch…")
            return

        try:
            if self.training_control is None:
                raise RuntimeError("No active training settings are available.")
            settings = self._read_training_settings(self.training_sample_count)
            applied = self.training_control.update(settings)
            self.run_event.set()
            self.pause_button.configure(text="Pause")
            self.epoch_var.set(f"Epoch: {self.current_epoch:,} / {applied.epochs:,}")
            self.status_var.set(
                f"Resuming toward epoch {applied.epochs:,} with learning rate "
                f"{applied.learning_rate:g}, batch size {applied.batch_size}, and "
                f"validation {applied.validation_fraction:g}."
            )
        except Exception as exc:
            messagebox.showerror("Cannot resume training", str(exc))

    def _stop_training(self):
        self.stop_event.set()
        self.run_event.set()  # Release a paused worker so it can stop.
        self.pause_button.configure(state="disabled")
        self.status_var.set("Stopping after the current batch…")

    def _finish_training_ui(self):
        self.train_button.configure(state="normal")
        self.pause_button.configure(state="disabled", text="Pause")
        self.stop_button.configure(state="disabled")
        self.training_control = None

    def _poll_training_queue(self):
        try:
            while True:
                message = self.training_queue.get_nowait()
                kind = message[0]

                if kind == "progress":
                    _, epoch, target_epochs, train_loss, val_loss = message
                    self.current_epoch = epoch
                    self.train_history.append((epoch, train_loss, val_loss))
                    self.epoch_var.set(f"Epoch: {epoch:,} / {target_epochs:,}")
                    if val_loss is None:
                        self.loss_var.set(f"Loss: {train_loss:.6g}")
                    else:
                        self.loss_var.set(f"Train: {train_loss:.6g}    Validation: {val_loss:.6g}")
                    self.status_var.set(f"Training… {100.0 * epoch / max(1, target_epochs):.1f}%")
                    self._draw_loss_curve()
                    if self.task_var.get() == "Function identification":
                        self._draw_function_plot()

                elif kind == "state":
                    _, state, epoch = message
                    self.current_epoch = epoch
                    if state == "paused":
                        self.pause_button.configure(text="Resume")
                        self.status_var.set(
                            "Paused. Adjust epochs, learning rate, batch size, or validation fraction, then press Resume."
                        )
                    elif state == "resumed":
                        self.pause_button.configure(text="Pause")

                elif kind == "finished":
                    _, stopped, completed = message
                    self.current_epoch = completed
                    self._finish_training_ui()
                    self._set_parameters_available(True)
                    self._refresh_parameter_layer_options()
                    self._refresh_parameter_view()
                    self.status_var.set(
                        "Training stopped; current parameters are available."
                        if stopped
                        else "Training complete; parameters are available."
                    )
                    self._draw_network()
                    self._draw_function_plot()

                elif kind == "error":
                    _, details = message
                    self._finish_training_ui()
                    self._set_parameters_available(False)
                    self.status_var.set("Training failed.")
                    messagebox.showerror("Training error", details)

        except queue.Empty:
            pass
        self.after(100, self._poll_training_queue)


    # ---------------------------- Parameter viewer ------------------------------

    def _set_parameters_available(self, available: bool):
        self.parameters_available = available and self.model is not None
        if hasattr(self, "parameters_button"):
            self.parameters_button.configure(
                state="normal" if self.parameters_available else "disabled"
            )
        if not self.parameters_available and hasattr(self, "parameter_tree"):
            self.parameter_summary_var.set(
                "Train a network or load a saved model to inspect its parameters."
            )
            self.parameter_page_var.set("")
            self.parameter_layer_var.set("")
            self.parameter_tree.delete(*self.parameter_tree.get_children())
            self.parameter_tree.configure(columns=())

    def _layer_name(self, layer_index: int) -> str:
        if self.model is None:
            return f"Layer {layer_index + 1}"
        last_index = len(self.model.config.layer_sizes) - 1
        if layer_index == 0:
            return "Input"
        if layer_index == last_index:
            return "Output"
        return f"Hidden {layer_index}"

    def _parameter_layer_labels(self) -> list[str]:
        if self.model is None:
            return []
        return [
            f"{index + 1}: {self._layer_name(index)} → {self._layer_name(index + 1)}"
            for index in range(len(self.model.weights))
        ]

    def _refresh_parameter_layer_options(self):
        if not hasattr(self, "parameter_layer_box"):
            return
        labels = self._parameter_layer_labels()
        self.parameter_layer_box.configure(values=labels)
        if labels and self.parameter_layer_var.get() not in labels:
            self.parameter_layer_var.set(labels[0])
        elif not labels:
            self.parameter_layer_var.set("")

    def _show_parameters(self):
        if not self.parameters_available or self.model is None:
            messagebox.showinfo(
                "Parameters unavailable",
                "Complete or stop a training run, or load a saved model, before viewing parameters.",
            )
            return
        self._refresh_parameter_layer_options()
        self._refresh_parameter_view()
        self.workspace_notebook.select(self.parameters_tab)

    def _parameter_selection_changed(self, _event=None):
        self.parameter_row_offset = 0
        self.parameter_column_offset = 0
        self._refresh_parameter_view()

    def _move_parameter_page(self, row_delta: int = 0, column_delta: int = 0):
        self.parameter_row_offset = max(
            0,
            self.parameter_row_offset + row_delta * self.parameter_rows_per_page,
        )
        self.parameter_column_offset = max(
            0,
            self.parameter_column_offset + column_delta * self.parameter_columns_per_page,
        )
        self._refresh_parameter_view()

    def _selected_parameter_layer(self) -> int:
        labels = self._parameter_layer_labels()
        selected = self.parameter_layer_var.get()
        if selected not in labels:
            raise ValueError("Select a valid layer connection.")
        return labels.index(selected)

    def _refresh_parameter_view(self):
        if not hasattr(self, "parameter_tree"):
            return
        if not self.parameters_available or self.model is None:
            self._set_parameters_available(False)
            return

        try:
            layer_index = self._selected_parameter_layer()
            kind = self.parameter_kind_var.get()
            if kind not in {"Weights", "Biases"}:
                raise ValueError("Select Weights or Biases.")

            weights = self.model.weights[layer_index]
            biases = self.model.biases[layer_index]
            matrix = weights if kind == "Weights" else biases.reshape(1, -1)

            row_count, column_count = matrix.shape
            maximum_row_offset = max(
                0,
                ((row_count - 1) // self.parameter_rows_per_page)
                * self.parameter_rows_per_page,
            )
            maximum_column_offset = max(
                0,
                ((column_count - 1) // self.parameter_columns_per_page)
                * self.parameter_columns_per_page,
            )
            self.parameter_row_offset = min(self.parameter_row_offset, maximum_row_offset)
            self.parameter_column_offset = min(
                self.parameter_column_offset,
                maximum_column_offset,
            )

            row_start = self.parameter_row_offset
            row_end = min(row_count, row_start + self.parameter_rows_per_page)
            column_start = self.parameter_column_offset
            column_end = min(
                column_count,
                column_start + self.parameter_columns_per_page,
            )

            visible_columns = ["row_label"] + [
                f"value_{column}" for column in range(column_start, column_end)
            ]
            self.parameter_tree.configure(columns=visible_columns)
            self.parameter_tree.heading(
                "row_label",
                text="Source neuron" if kind == "Weights" else "Parameter",
            )
            self.parameter_tree.column(
                "row_label",
                width=125,
                minwidth=100,
                stretch=False,
                anchor="w",
            )

            for column in range(column_start, column_end):
                column_id = f"value_{column}"
                heading = (
                    f"To neuron {column + 1}"
                    if kind == "Weights"
                    else f"Neuron {column + 1}"
                )
                self.parameter_tree.heading(column_id, text=heading)
                self.parameter_tree.column(
                    column_id,
                    width=118,
                    minwidth=90,
                    stretch=False,
                    anchor="e",
                )

            self.parameter_tree.delete(*self.parameter_tree.get_children())
            for row in range(row_start, row_end):
                row_label = f"Neuron {row + 1}" if kind == "Weights" else "Bias"
                values = [row_label] + [
                    f"{float(matrix[row, column]):.9g}"
                    for column in range(column_start, column_end)
                ]
                self.parameter_tree.insert("", "end", values=values)

            values = matrix.ravel()
            source_name = self._layer_name(layer_index)
            target_name = self._layer_name(layer_index + 1)
            self.parameter_summary_var.set(
                f"Connection {layer_index + 1}: {source_name} → {target_name}. "
                f"Weight shape {weights.shape}; bias shape {biases.shape}; "
                f"{weights.size + biases.size:,} parameters in this connection. "
                f"Viewing {kind.lower()}: min {np.min(values):.6g}, "
                f"max {np.max(values):.6g}, mean {np.mean(values):.6g}, "
                f"standard deviation {np.std(values):.6g}, "
                f"L2 norm {np.linalg.norm(values):.6g}."
            )
            self.parameter_page_var.set(
                f"Rows {row_start + 1}–{row_end} of {row_count}; "
                f"columns {column_start + 1}–{column_end} of {column_count}"
            )

            self.parameter_previous_rows_button.configure(
                state="normal" if row_start > 0 else "disabled"
            )
            self.parameter_next_rows_button.configure(
                state="normal" if row_end < row_count else "disabled"
            )
            self.parameter_previous_columns_button.configure(
                state="normal" if column_start > 0 else "disabled"
            )
            self.parameter_next_columns_button.configure(
                state="normal" if column_end < column_count else "disabled"
            )
        except Exception as exc:
            self.parameter_summary_var.set(str(exc))
            self.parameter_page_var.set("")
            self.parameter_tree.delete(*self.parameter_tree.get_children())

    def _export_parameters_csv(self):
        if not self.parameters_available or self.model is None:
            messagebox.showinfo(
                "Parameters unavailable",
                "Complete or stop a training run, or load a saved model, before exporting parameters.",
            )
            return

        filename = filedialog.asksaveasfilename(
            title="Export network parameters",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not filename:
            return

        try:
            with Path(filename).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "connection",
                        "source_layer",
                        "target_layer",
                        "parameter_type",
                        "source_neuron",
                        "target_neuron",
                        "value",
                    ]
                )
                x_mean, x_std = self.model.x_mean.ravel(), self.model.x_std.ravel()
                # Without normalization, every mean is 0 and every spread is 1.
                if np.any(x_mean != 0.0) or np.any(x_std != 1.0):
                    connection = [1, self._layer_name(0), self._layer_name(1)]
                    for neuron, (mean, std) in enumerate(zip(x_mean, x_std), start=1):
                        writer.writerow([*connection, "input mean (subtract it)", neuron, "", f"{float(mean):.17g}"])
                        writer.writerow([*connection, "input spread (then divide by it)", neuron, "", f"{float(std):.17g}"])
                for layer_index, (weights, biases) in enumerate(
                    zip(self.model.weights, self.model.biases)
                ):
                    source_name = self._layer_name(layer_index)
                    target_name = self._layer_name(layer_index + 1)
                    for source_neuron in range(weights.shape[0]):
                        for target_neuron in range(weights.shape[1]):
                            writer.writerow(
                                [
                                    layer_index + 1,
                                    source_name,
                                    target_name,
                                    "weight",
                                    source_neuron + 1,
                                    target_neuron + 1,
                                    f"{float(weights[source_neuron, target_neuron]):.17g}",
                                ]
                            )
                    for target_neuron, value in enumerate(biases.ravel()):
                        writer.writerow(
                            [
                                layer_index + 1,
                                source_name,
                                target_name,
                                "bias",
                                "",
                                target_neuron + 1,
                                f"{float(value):.17g}",
                            ]
                        )
            self.status_var.set(f"Exported parameters to {Path(filename).name}.")
        except Exception as exc:
            messagebox.showerror("Could not export parameters", str(exc))

    # ------------------------------ Prediction ----------------------------------

    def _predict(self):
        if self.model is None:
            messagebox.showwarning("No network", "Build or load a network first.")
            return

        try:
            values = [float(value.strip()) for value in self.predict_input_var.get().split(",")]
            if len(values) != self.model.config.input_size:
                raise ValueError(
                    f"Expected {self.model.config.input_size} input values, but received {len(values)}."
                )

            x = np.asarray(values, dtype=float).reshape(1, -1)
            prediction = self.model.predict(x)[0]
            config = self.model.config

            lines = [
                f"Input: {np.array2string(x[0], precision=6)}",
                f"Task: {config.task}",
                f"Raw output: {np.array2string(prediction, precision=6)}",
                "",
            ]

            if config.task == "Binary classification":
                label = int(prediction[0] >= 0.5)
                lines.append(f"Predicted class: {label}")
                if config.output_activation == "Sigmoid":
                    lines.append(f"Probability of class 1: {prediction[0]:.4%}")
                else:
                    lines.append(f"Output score for class 1: {prediction[0]:.8g}")
            elif config.task == "Multiclass classification":
                label = int(np.argmax(prediction))
                lines.append(f"Predicted class: {label}")
                if config.output_activation == "Softmax":
                    lines.append("Class probabilities:")
                    for index, probability in enumerate(prediction):
                        lines.append(f"  class {index}: {probability:.4%}")
                else:
                    lines.append("Class output scores:")
                    for index, score in enumerate(prediction):
                        lines.append(f"  class {index}: {score:.8g}")
            else:
                lines.append("Regression prediction:")
                for index, value in enumerate(prediction):
                    lines.append(f"  output {index}: {value:.8g}")

            self.prediction_output.configure(state="normal")
            self.prediction_output.delete("1.0", "end")
            self.prediction_output.insert("1.0", "\n".join(lines))
            self.prediction_output.configure(state="disabled")
            self.status_var.set("Prediction complete.")

        except Exception as exc:
            messagebox.showerror("Cannot predict", str(exc))

    # ----------------------------- Visualization --------------------------------

    def _draw_network(self):
        canvas = self.network_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 500)
        height = max(canvas.winfo_height(), 400)

        try:
            config = self.model.config if self.model else self._read_config()
        except Exception:
            return

        sizes = config.layer_sizes
        layer_count = len(sizes)
        margin_x, margin_y = 70, 55
        usable_width = max(1, width - 2 * margin_x)
        usable_height = max(1, height - 2 * margin_y)

        x_positions = [
            margin_x + i * usable_width / max(1, layer_count - 1) for i in range(layer_count)
        ]

        display_counts = [min(size, 12) for size in sizes]
        layer_points: list[list[tuple[float, float]]] = []

        for x_pos, count in zip(x_positions, display_counts):
            if count == 1:
                y_positions = [height / 2]
            else:
                spacing = usable_height / max(1, count - 1)
                y_positions = [margin_y + j * spacing for j in range(count)]
            layer_points.append([(x_pos, y) for y in y_positions])

        # Draw connections first.
        total_connections = sum(a * b for a, b in zip(display_counts[:-1], display_counts[1:]))
        for layer_index in range(layer_count - 1):
            left = layer_points[layer_index]
            right = layer_points[layer_index + 1]
            for source in left:
                for target in right:
                    canvas.create_line(
                        source[0] + 11,
                        source[1],
                        target[0] - 11,
                        target[1],
                        fill="#c8ccd4",
                        width=1 if total_connections < 250 else 0.5,
                    )

        labels = ["Input", *[f"Hidden {i + 1}" for i in range(len(sizes) - 2)], "Output"]
        for layer_index, (size, points, x_pos, label) in enumerate(
            zip(sizes, layer_points, x_positions, labels)
        ):
            canvas.create_text(
                x_pos,
                22,
                text=f"{label}\n{size} neuron{'s' if size != 1 else ''}",
                justify="center",
                font=("TkDefaultFont", 9, "bold"),
                fill="#202124",
            )
            for node_index, (x, y) in enumerate(points):
                if layer_index == 0:
                    fill = "#dbeafe"
                    outline = "#2563eb"
                elif layer_index == layer_count - 1:
                    fill = "#dcfce7"
                    outline = "#16a34a"
                else:
                    fill = "#ede9fe"
                    outline = "#7c3aed"

                canvas.create_oval(
                    x - 11,
                    y - 11,
                    x + 11,
                    y + 11,
                    fill=fill,
                    outline=outline,
                    width=2,
                )
                if size <= 12:
                    canvas.create_text(x, y, text=str(node_index + 1), font=("TkDefaultFont", 7))

            if size > 12:
                canvas.create_text(
                    x_pos,
                    height - 20,
                    text=f"Showing 12 of {size}",
                    fill="#666666",
                    font=("TkDefaultFont", 8),
                )


    def _draw_loss_curve(self):
        canvas = self.loss_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 500)
        height = max(canvas.winfo_height(), 350)
        left, right, top, bottom = 64, 24, 24, 52

        canvas.create_line(left, top, left, height - bottom, fill="#555555")
        canvas.create_line(left, height - bottom, width - right, height - bottom, fill="#555555")
        canvas.create_text(18, height / 2, text="Loss", angle=90, fill="#444444")
        canvas.create_text(width / 2, height - 16, text="Epoch", fill="#444444")

        if not self.train_history:
            canvas.create_text(
                width / 2,
                height / 2,
                text="Train the network to see its loss curve.",
                fill="#777777",
                font=("TkDefaultFont", 11),
            )
            return

        epochs = np.array([row[0] for row in self.train_history], dtype=float)
        train_losses = np.array([row[1] for row in self.train_history], dtype=float)
        has_val = any(row[2] is not None for row in self.train_history)
        val_losses = (
            np.array([np.nan if row[2] is None else row[2] for row in self.train_history], dtype=float)
            if has_val
            else None
        )

        all_losses = train_losses
        if val_losses is not None:
            all_losses = np.concatenate([train_losses, val_losses[np.isfinite(val_losses)]])
        positive = all_losses[all_losses > 0]
        use_log = len(positive) and np.max(positive) / np.min(positive) > 100

        if use_log:
            transform = lambda values: np.log10(np.maximum(values, 1e-12))
            transformed_all = transform(all_losses)
        else:
            transform = lambda values: values
            transformed_all = all_losses

        x_min, x_max = float(np.min(epochs)), float(np.max(epochs))
        if x_max == x_min:
            x_max = x_min + 1.0
        y_min, y_max = float(np.nanmin(transformed_all)), float(np.nanmax(transformed_all))
        if y_max == y_min:
            y_max = y_min + 1.0

        plot_width = width - left - right
        plot_height = height - top - bottom

        def project_x(value):
            return left + (value - x_min) / (x_max - x_min) * plot_width

        def project_y(value):
            return top + (y_max - value) / (y_max - y_min) * plot_height

        # Grid and tick labels.
        for fraction in np.linspace(0, 1, 5):
            y = top + fraction * plot_height
            canvas.create_line(left, y, width - right, y, fill="#ececec")
            tick_value = y_max - fraction * (y_max - y_min)
            label = f"10^{tick_value:.1f}" if use_log else f"{tick_value:.3g}"
            canvas.create_text(left - 8, y, text=label, anchor="e", fill="#666666", font=("TkDefaultFont", 8))

        for fraction in np.linspace(0, 1, 5):
            x = left + fraction * plot_width
            tick_epoch = x_min + fraction * (x_max - x_min)
            canvas.create_text(x, height - bottom + 18, text=f"{tick_epoch:.0f}", fill="#666666", font=("TkDefaultFont", 8))

        def draw_series(values, color, dash=None):
            transformed = transform(values)
            points = []
            for epoch, value in zip(epochs, transformed):
                if np.isfinite(value):
                    points.extend([project_x(epoch), project_y(value)])
            if len(points) >= 4:
                canvas.create_line(*points, fill=color, width=2, smooth=True, dash=dash)
            elif len(points) == 2:
                x, y = points
                canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline=color)

        draw_series(train_losses, "#4f46e5")
        if val_losses is not None:
            draw_series(val_losses, "#dc2626", dash=(5, 3))

        legend_x = width - right - 155
        canvas.create_line(legend_x, top + 8, legend_x + 24, top + 8, fill="#4f46e5", width=2)
        canvas.create_text(legend_x + 30, top + 8, text="Training", anchor="w", fill="#333333")
        if val_losses is not None:
            canvas.create_line(
                legend_x,
                top + 28,
                legend_x + 24,
                top + 28,
                fill="#dc2626",
                width=2,
                dash=(5, 3),
            )
            canvas.create_text(legend_x + 30, top + 28, text="Validation", anchor="w", fill="#333333")

        if use_log:
            canvas.create_text(
                left + 6,
                top + 6,
                text="log scale",
                anchor="nw",
                fill="#777777",
                font=("TkDefaultFont", 8),
            )

    def _draw_function_plot(self):
        if not hasattr(self, "function_canvas"):
            return
        canvas = self.function_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 500)
        height = max(canvas.winfo_height(), 320)
        left, right, top, bottom = 66, 24, 24, 48

        canvas.create_line(left, top, left, height - bottom, fill="#555555")
        canvas.create_line(left, height - bottom, width - right, height - bottom, fill="#555555")
        canvas.create_text(width / 2, height - 14, text="x", fill="#444444")
        canvas.create_text(18, height / 2, text="f(x)", angle=90, fill="#444444")

        if self.task_var.get() != "Function identification":
            self.function_plot_status_var.set("Select Function identification in the Task setting to use this view.")
            canvas.create_text(
                width / 2,
                height / 2,
                text="Function comparison is available in Function identification mode.",
                fill="#777777",
            )
            return

        try:
            expression, parameters, minimum, maximum, *_ = self._read_function_spec()
            dense_x = np.linspace(minimum, maximum, 500, dtype=float)
            true_y = self._evaluate_target_function(dense_x, expression, parameters)
            predicted_y = None
            if self.model is not None and self.model.config.task == "Function identification":
                predicted_y = self.model.predict(dense_x.reshape(-1, 1))[:, 0]
                if not np.all(np.isfinite(predicted_y)):
                    predicted_y = None

            series = [true_y]
            if predicted_y is not None:
                series.append(predicted_y)
            if self.function_y_train is not None:
                series.append(self.function_y_train)
            combined = np.concatenate([np.ravel(values) for values in series])
            y_min, y_max = float(np.min(combined)), float(np.max(combined))
            padding = max(1e-6, 0.08 * max(1e-6, y_max - y_min))
            y_min -= padding
            y_max += padding

            plot_width = width - left - right
            plot_height = height - top - bottom

            def px(value):
                return left + (value - minimum) / (maximum - minimum) * plot_width

            def py(value):
                return top + (y_max - value) / (y_max - y_min) * plot_height

            for fraction in np.linspace(0.0, 1.0, 5):
                x_pos = left + fraction * plot_width
                x_value = minimum + fraction * (maximum - minimum)
                canvas.create_line(x_pos, top, x_pos, height - bottom, fill="#eeeeee")
                canvas.create_text(x_pos, height - bottom + 17, text=f"{x_value:.3g}", fill="#666666", font=("TkDefaultFont", 8))

                y_pos = top + fraction * plot_height
                y_value = y_max - fraction * (y_max - y_min)
                canvas.create_line(left, y_pos, width - right, y_pos, fill="#eeeeee")
                canvas.create_text(left - 8, y_pos, text=f"{y_value:.3g}", anchor="e", fill="#666666", font=("TkDefaultFont", 8))

            def draw_line(x_values, y_values, color, dash=None, width_value=2):
                points = []
                for x_value, y_value in zip(x_values, y_values):
                    points.extend([px(float(x_value)), py(float(y_value))])
                if len(points) >= 4:
                    canvas.create_line(*points, fill=color, width=width_value, smooth=True, dash=dash)

            draw_line(dense_x, true_y, "#2563eb", width_value=2)
            if predicted_y is not None:
                draw_line(dense_x, predicted_y, "#dc2626", dash=(6, 3), width_value=2)

            if self.function_x is not None and self.function_y_train is not None:
                stride = max(1, len(self.function_x) // 250)
                for x_value, y_value in zip(self.function_x[::stride], self.function_y_train[::stride]):
                    x_pos, y_pos = px(float(x_value)), py(float(y_value))
                    canvas.create_oval(x_pos - 2, y_pos - 2, x_pos + 2, y_pos + 2, fill="#555555", outline="")

            legend_x = width - right - 180
            canvas.create_line(legend_x, top + 8, legend_x + 25, top + 8, fill="#2563eb", width=2)
            canvas.create_text(legend_x + 31, top + 8, text="Target function", anchor="w", fill="#333333")
            if predicted_y is not None:
                canvas.create_line(legend_x, top + 28, legend_x + 25, top + 28, fill="#dc2626", width=2, dash=(6, 3))
                canvas.create_text(legend_x + 31, top + 28, text="Network prediction", anchor="w", fill="#333333")

            if predicted_y is None:
                self.function_plot_status_var.set("Blue: target function. Build or train the network to add its prediction.")
            else:
                rmse = float(np.sqrt(np.mean((predicted_y - true_y) ** 2)))
                self.function_plot_status_var.set(f"Blue: target function   Red: network prediction   Dense-range RMSE: {rmse:.6g}")
        except Exception as exc:
            self.function_plot_status_var.set(str(exc))
            canvas.create_text(width / 2, height / 2, text=str(exc), fill="#a33", width=width - 100)

    # ----------------------------- Save and load --------------------------------

    def _save_model(self):
        if self.model is None:
            messagebox.showwarning("No model", "Build or train a model before saving it.")
            return

        filename = filedialog.asksaveasfilename(
            title="Save neural network",
            defaultextension=".npz",
            filetypes=[("NumPy model", "*.npz")],
        )
        if not filename:
            return

        try:
            config = self.model.config
            metadata = {
                "architecture": config.layer_sizes,
                "input_size": config.input_size,
                "hidden_sizes": config.hidden_sizes,
                "output_size": config.output_size,
                "task": config.task,
                "hidden_activation": config.hidden_activation,
                "output_activation": config.output_activation,
                "seed": config.seed,
                "x_mean": self.model.x_mean.tolist(),
                "x_std": self.model.x_std.tolist(),
            }
            if config.task == "Function identification":
                metadata["function_spec"] = {
                    "expression": self.function_expression_var.get(),
                    "parameters": self.function_parameters_var.get(),
                    "minimum": self.function_min_var.get(),
                    "maximum": self.function_max_var.get(),
                    "samples": self.function_samples_var.get(),
                    "noise": self.function_noise_var.get(),
                }
            arrays = {"metadata": np.array(json.dumps(metadata))}
            for index, (weight, bias) in enumerate(zip(self.model.weights, self.model.biases)):
                arrays[f"weight_{index}"] = weight
                arrays[f"bias_{index}"] = bias
            np.savez_compressed(filename, **arrays)
            self.status_var.set(f"Saved {Path(filename).name}.")
        except Exception as exc:
            messagebox.showerror("Could not save model", str(exc))

    def _load_model(self):
        filename = filedialog.askopenfilename(
            title="Load neural network",
            filetypes=[("NumPy model", "*.npz"), ("All files", "*.*")],
        )
        if not filename:
            return

        try:
            with np.load(filename, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
                config = NetworkConfig(
                    input_size=int(metadata["input_size"]),
                    hidden_sizes=[int(value) for value in metadata["hidden_sizes"]],
                    output_size=int(metadata["output_size"]),
                    task=str(metadata["task"]),
                    hidden_activation=str(metadata["hidden_activation"]),
                    output_activation=(
                        str(metadata.get("output_activation", default_output_activation(str(metadata["task"]))))
                        if metadata.get("output_activation", default_output_activation(str(metadata["task"])))
                        in OUTPUT_ACTIVATIONS
                        else default_output_activation(str(metadata["task"]))
                    ),
                    seed=int(metadata["seed"]),
                )
                model = MLP(config)
                for index in range(len(model.weights)):
                    model.weights[index] = np.array(archive[f"weight_{index}"], dtype=float)
                    model.biases[index] = np.array(archive[f"bias_{index}"], dtype=float)
                model.x_mean = np.asarray(metadata.get("x_mean", [[0.0] * config.input_size]), dtype=float)
                model.x_std = np.asarray(metadata.get("x_std", [[1.0] * config.input_size]), dtype=float)

            self.model = model
            self.architecture_var.set(", ".join(str(value) for value in config.layer_sizes))
            self.task_var.set(config.task)
            self.activation_var.set(config.hidden_activation)
            self.output_activation_var.set(config.output_activation)
            self.seed_var.set(str(config.seed))
            function_spec = metadata.get("function_spec", {})
            if function_spec:
                self.function_expression_var.set(str(function_spec.get("expression", self.function_expression_var.get())))
                self.function_parameters_var.set(str(function_spec.get("parameters", self.function_parameters_var.get())))
                self.function_min_var.set(str(function_spec.get("minimum", self.function_min_var.get())))
                self.function_max_var.set(str(function_spec.get("maximum", self.function_max_var.get())))
                self.function_samples_var.set(str(function_spec.get("samples", self.function_samples_var.get())))
                self.function_noise_var.set(str(function_spec.get("noise", self.function_noise_var.get())))
                try:
                    self._generate_function_data(update_editor=True)
                except Exception:
                    pass
            self.train_history.clear()
            self._set_parameters_available(True)
            self._refresh_parameter_layer_options()
            self._refresh_parameter_view()
            self._draw_network()
            self._draw_loss_curve()
            self._draw_function_plot()
            self.status_var.set(f"Loaded {Path(filename).name}; parameters are available.")
        except Exception as exc:
            messagebox.showerror("Could not load model", str(exc))


if __name__ == "__main__":
    app = NeuralNetworkDesigner()
    app.mainloop()
