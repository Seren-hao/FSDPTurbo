# Automatic Registration of Built-in Models

`fsdp_turbo.models` uses PEP 562 lazy resolution. When `fsdp_turbo.models` or one of its submodules is imported,
`models/__init__.py` imports only the `_BUILTIN_MODELS` name mapping; model classes are declared only under `TYPE_CHECKING`,
and no model implementation is imported at runtime. Only when a package attribute is accessed or a name is looked up does `importlib.import_module` import the corresponding module,
and the `@register_model(...)` decorator in that module then registers the class into the class registry of `fsdp_turbo.models.utils`.

Therefore the lookup function can be imported directly, without manually importing model implementations first:

```python
from fsdp_turbo.models.utils import get_model_by_name

model_class = get_model_by_name("qwen4_exp")
```

The current mapping between built-in model names and classes is:

| Model Name | Model Class |
| --- | --- |
| `kimi_k3` | `KimiK3ForConditionalGeneration` |
| `qwen4_exp` | `Qwen4ExpForConditionalGeneration` |
| `qwen3_5` | `Qwen3_5ForConditionalGeneration` |
| `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` |

When a built-in name is queried for the first time, `get_model_by_name` imports the corresponding module and triggers `@register_model(...)`,
then returns the actual model class; an unknown name returns `None`, and names are matched exactly against the original string.
Repeated imports use Python's module cache, so the decorator does not run again.

Importing `fsdp_turbo.models.utils` only initializes the parent package and reads `_BUILTIN_MODELS`; it does not import or register any model class.
Registration happens when the corresponding modeling module is imported for the first time. `models.utils` itself provides only registration and lookup functions,
and does not import model implementations back, avoiding circular imports. Importing only `fsdp_turbo` or other submodules that do not go through `models`
does not trigger model imports.

You can also import model classes on demand through package attributes:

```python
from fsdp_turbo.models import Qwen3_5ForConditionalGeneration
```

Importing a model module on demand also executes its dependencies, such as Transformers, PyTorch, operators, and device detection.
If that module fails to import, the exception propagates upward from the lookup or attribute access, without affecting other models that were not imported.

This class registry is independent of the Transformers `AutoConfig` / `AutoModel` registry.
To load Kimi through Transformers with `trust_remote_code=False`, first call the registration function provided by the model package,
and register the configuration and model classes in the repository with Transformers:

```python
from fsdp_turbo.models.kimi.kimi_k3 import register_kimi_k3

register_kimi_k3()
```

This function and the `@register_model(...)` registry above are two independent mechanisms; for the complete loading flow, see
[Kimi K3 example](../../../examples/kimi_k3/README.md).
