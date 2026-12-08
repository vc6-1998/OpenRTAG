VALID_MODALITIES = ("text", "structure", "label")
VALID_DEGRADATIONS = ("sparsity", "noise", "imbalance")
KNOWN_SINGLE_DATA_TYPES = frozenset(
    f"{modality}_{degradation}"
    for modality in VALID_MODALITIES
    for degradation in VALID_DEGRADATIONS
)


def is_composite_data_type(data_type: str) -> bool:
    return isinstance(data_type, str) and "__" in data_type


def parse_single_data_type(data_type: str) -> tuple[str, str]:
    if not isinstance(data_type, str) or not data_type:
        raise ValueError("Scenario data_type must be a non-empty string.")
    if data_type not in KNOWN_SINGLE_DATA_TYPES:
        supported = ", ".join(sorted(KNOWN_SINGLE_DATA_TYPES))
        raise ValueError(
            f"Unsupported single scenario data_type: {data_type!r}. "
            f"Expected one of: {supported}."
        )
    return tuple(data_type.split("_", 1))


def parse_composite_data_type(data_type: str) -> list[str]:
    if not is_composite_data_type(data_type):
        raise ValueError(
            f"Composite scenario must use '__' between components, got: {data_type!r}."
        )

    components = data_type.split("__")
    if len(components) != 2:
        raise ValueError(
            f"Q5 composite scenario must contain exactly 2 components, got "
            f"{len(components)} in {data_type!r}."
        )

    parsed = [parse_single_data_type(component) for component in components]
    modalities = [modality for modality, _ in parsed]
    if len(set(modalities)) != len(modalities):
        raise ValueError(
            f"Q5 composite scenario must use distinct modalities, got "
            f"{components!r}."
        )
    return components


def parse_data_type(data_type: str) -> list[str]:
    if data_type == "normal":
        return []
    if is_composite_data_type(data_type):
        return parse_composite_data_type(data_type)
    parse_single_data_type(data_type)
    return [data_type]


def get_component_data_type(data_type: str, modality: str):
    if modality not in VALID_MODALITIES:
        raise ValueError(
            f"Unsupported modality: {modality!r}. Expected one of {VALID_MODALITIES}."
        )
    for component in parse_data_type(data_type):
        component_modality, _ = parse_single_data_type(component)
        if component_modality == modality:
            return component
    return None


def data_type_has_component(data_type: str, component: str) -> bool:
    parse_single_data_type(component)
    return component in parse_data_type(data_type)
