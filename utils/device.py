import torch


def resolve_device_spec(device=None, gpu_id=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = str(device).strip().lower()

    if device == "cpu":
        return "cpu"

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            return "cpu"
        if ":" in device:
            return device
        if gpu_id is None:
            gpu_id = 0
        return f"cuda:{int(gpu_id)}"

    return device


def add_device_arguments(parser, default_device=None, device_help="Execution device"):
    parser.add_argument(
        "--device",
        default=default_device or ("cuda" if torch.cuda.is_available() else "cpu"),
        help=device_help,
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=None,
        help="CUDA GPU index used when --device is cuda",
    )
    return parser
