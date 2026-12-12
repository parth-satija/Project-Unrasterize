# Markdown and media

A quick tour of what renders on this site. Compare against the source to see the syntax.

## Images

![A simple pipeline diagram](../assets/diagram.svg)

Images scale to the column width. Animated GIFs play inline exactly like any other image.

## Callouts

> [!NOTE]
> Useful information that readers should know.

> [!TIP]
> Optional advice that makes life easier.

> [!IMPORTANT]
> Key information needed to succeed.

> [!WARNING]
> Something that needs attention.

> [!CAUTION]
> Potential for negative consequences.

## Code

```python
def blend(a: float, b: float, t: float) -> float:
    """Linear interpolation between a and b."""
    return a * (1.0 - t) + b * t
```

```rust
fn main() {
    println!("syntax highlighting, with a copy button");
}
```

Inline `code` looks like this.

## Tables

| Model | Input | Output |
| --- | --- | --- |
| `co1impostor` | Source views | RGB, normal, alpha, depth |
| `co2texgeo` | Source views | RGB, normal, alpha, depth |

## Lists and tasks

- [x] Folders become categories
- [x] README is the home page
- [ ] Your next page here

1. Ordered lists
2. Work as expected
   - and can be nested

<details>
<summary>Collapsible section</summary>

Hidden content, with **markdown** inside.

</details>
