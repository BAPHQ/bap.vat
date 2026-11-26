# BAP VAT

Draw thousands of animated characters in Unity with almost no CPU cost.

BAP VAT bakes a skinned mesh's animations into textures once in the editor. At runtime, the GPU plays them back for every instance in a single draw call, with no `Animator` and no `SkinnedMeshRenderer`. It's a good fit for crowds, swarms, mobs and other large groups of animated characters.

- **Bake once:** pick a prefab and its clips, press **Bake**.
- **Blend up to 8 clips per instance:** for example, walk on the legs while attacking with the arms.
- **Mask by bone:** use a Unity `AvatarMask` to limit a clip to part of the body.
- **One draw call per material:** every instance is drawn together.
- **CPU pose sampling:** read any instance's pose back, for example to hand it to a ragdoll.
- **No dependencies:** works with any render pipeline that supports compute shaders.

---

## Install

Add the package to your project's `Packages/manifest.json`:

```json
"bap.vat": "https://github.com/BAPHQ/bap.vat.git"
```

Add `#<commit>` to the end of the URL to pin a version. Requires Unity 6 and a platform with compute shader support.

---

## How it works

```
Editor                         Runtime (every frame)
──────                         ─────────────────────
Prefab + clips                 You fill in each instance:
      │                        position, clips, times, weights
      ▼                                    │
  [ Bake ]                                 ▼
      │                        GPUSkinner_Blend.compute
      ▼                        blends each instance's clips
BakedGPUAnimation asset ─────▶ into final bone matrices
(mesh + textures)                          │
                                           ▼
                               Your shader skins the mesh
                               (GPUSkinner.hlsl), one draw
                               for all instances
```

---

## 1. Bake an animation

1. **Create the asset:** right-click in the Project window and choose **Create → BAP → VAT → Baked GPU Animation**.
2. **Target Object:** set it to a prefab that has a `SkinnedMeshRenderer`.
3. **Configs:** add one entry per clip, with an optional `AvatarMask`.
4. **Bake:** press **Bake**.

The baked mesh and textures are saved inside the asset. Re-bake whenever the clips or the model change.

| Setting | What it does |
| --- | --- |
| **Frame Rate** | Samples per second. Lower values use less texture memory; playback is smoothed between frames either way. |
| **Lock Root Bone** | Removes root motion by pinning the root bone in place. Turn it off for in-place clips that move the hips, such as a fall. |
| **Bone Texture Size** | Must fit one texel per vertex: `size × size ≥ vertex count`. |
| **Mask Texture Size** | Must fit `clips × bones`. |
| **Transform Texture Size** | Must fit `total frames × bones × 4`. |

If a texture is too small, the bake stops and the console tells you how much space it needs.

### What the bake produces

The bake saves five sub-assets inside the `BakedGPUAnimation`: a copy of the mesh, and four textures. All four textures are square, uncompressed `RGBAFloat` (16 bytes per texel), with point filtering and no mipmaps. That makes each texel an exact value the shaders read directly, never a filtered blend.

Every texture is used as one long list of texels, filled row by row:

```
index → texel (index % size, index / size)

  0   1   2   3  …  size-1
size …                       ← row 1
…
```

#### Bone lookup and bone weight textures: one texel per vertex

These two textures describe how each vertex is attached to the skeleton. Texel `i` belongs to vertex `i` of the baked mesh. The shader finds it from `SV_VertexID`.

| Texture | R | G | B | A |
| --- | --- | --- | --- | --- |
| **BoneLookupTexture** | bone index 0 | bone index 1 | bone index 2 | bone index 3 |
| **BoneWeightTexture** | weight 0 | weight 1 | weight 2 | weight 3 |

Both match the four bone influences in the mesh's `boneWeights`. Bone indices follow the order of the `SkinnedMeshRenderer`'s `bones` array.

#### Bone mask texture: one texel per (clip, bone)

```
index = clip × boneCount + bone
```

**R** is `1` if the clip may move that bone and `0` if its `AvatarMask` turns the bone off. G, B and A are unused. A clip without a mask has every bone set to `1`, and so does any bone the mask doesn't list.

#### Transform texture: one matrix per (frame, bone)

This texture holds the animation itself: every bone's matrix for every baked frame of every clip.

Each matrix takes **4 texels stacked vertically**, one per matrix row. So the texture is read as bands 4 texels tall:

```
matrix = globalFrame × boneCount + bone
x      = matrix % size
y      = (matrix / size) × 4

        x →
y      ┌──────┬──────┬──────┬─
       │ m0   │ m1   │ m2   │ …   row 0 of each matrix
y + 1  │      │      │      │     row 1
y + 2  │      │      │      │     row 2
y + 3  │      │      │      │     row 3 (always 0,0,0,1, not read)
       ├──────┼──────┼──────┼─
       │ next band of matrices …
```

Each matrix is the bone's world transform multiplied by its bind pose. Applied to a vertex in the baked mesh's bind pose, it moves the vertex to where that bone puts it in that frame.

Clips are packed back to back, in the order they appear in **Configs**:

```
globalFrame:  0 ……… 29 | 30 ……………… 74 | 75 …
              clip 0    | clip 1         | clip 2
```

Each clip's start and length are stored in **Clip Meta Data**:

| Field | Meaning |
| --- | --- |
| `StartFrame` | The clip's first global frame. |
| `FrameCount` | `ceil(clip length × frame rate)`. |
| `LengthSeconds` | `FrameCount / frame rate`, for working out normalised time. |
| `Loop` | Copied from the clip's **Loop Time**. |

Looping clips are sampled without their final frame, which matches the first. Playback wraps from the last baked frame straight back to the first, so there's no hitch at the loop point. Other clips do include their final frame, and playback holds it at the end. Either way, the GPU blends smoothly between the two nearest baked frames.

#### Sizing the textures

Each transform texel holds a quarter of a matrix, so:

```
frames that fit = size² ÷ 4 ÷ boneCount
```

For example, a **128 × 128** transform texture with a **30-bone** skeleton fits 136 frames: about 4.5 seconds of animation at 30 fps across all clips, using 256 KB. Doubling the size to 256 fits four times as much. The default **16 × 16** mask texture fits 256 (clip, bone) pairs, which is 8 clips for a 30-bone skeleton.

---

## 2. Draw instances

Create a `GPUSkinner` and give it:
- the baked asset;
- the blend compute shader, `Runtime/Shaders/GPUSkinner_Blend.compute`;
- one material per submesh;
- how many instances it can hold.

Then, every frame, fill in `Instances` and call `Render`.

```csharp
using BAP.VAT;
using UnityEngine;

public class Crowd : MonoBehaviour
{
    [SerializeField] private BakedGPUAnimation _animation;
    [SerializeField] private ComputeShader _blendShader; // GPUSkinner_Blend
    [SerializeField] private Material[] _materials;      // one per submesh
    [SerializeField] private AnimationClip _walk;
    [SerializeField] private int _count = 500;

    private GPUSkinner _skinner;
    private int _walkClip;
    private float _walkLength;

    private void OnEnable()
    {
        _skinner = new GPUSkinner(_animation, _blendShader, _materials, _count);
        _animation.TryGetClipIndex(_walk, out _walkClip);
        _walkLength = _animation.MetaData[_walkClip].LengthSeconds;
    }

    private void Update()
    {
        for (var i = 0; i < _count; i++)
        {
            ref var instance = ref _skinner.Instances[i];

            var position = new Vector3(i % 25, 0f, i / 25) * 2f;
            instance.ObjectToWorld = Matrix4x4.TRS(position, Quaternion.identity, Vector3.one);

            // Slot 0 plays the walk at full weight. Time is normalised: 0 = start, 1 = end.
            instance.ClearSlots();
            instance.SetSlot(0, _walkClip, Mathf.Repeat((Time.time + i * 0.1f) / _walkLength, 1f), 1f);
        }

        // The bounds must contain every instance, or Unity may cull the draw
        _skinner.Render(_count, new Bounds(Vector3.zero, Vector3.one * 200f));
    }

    private void OnDisable()
    {
        _skinner?.Dispose();
        _skinner = null;
    }
}
```

`_skinner.MeshReach` tells you how far the mesh extends from an instance's origin, which helps you build tight bounds.

### Blending clips with slots

Each instance has **8 slots**. Each slot holds a clip, a normalised time (0–1) and a weight (0–1).

- **Higher slots win.** Slot 7 overrides slot 6, which overrides slot 5, and so on.
- **Masks narrow a slot.** A slot only affects the bones its clip's `AvatarMask` allows.
- **Weights cross-fade.** Set a slot to 0.5 to blend halfway with the slots below it.

For example, layering an attack over a walk:

```csharp
instance.SetSlot(0, walkClip,   walkTime,   1f); // full body
instance.SetSlot(1, attackClip, attackTime, 1f); // baked with an upper body mask
```

The legs keep walking while the arms attack.

### Reading a pose on the CPU

`BakedGPUAnimation.SampleBones(instance, matrices)` works out the same pose the GPU draws, as a world space skinning matrix per bone. Use it to hand a pose to a ragdoll or to attach objects to bones.

### Turning off unused passes

Each enabled shader pass skins every instance again. Switch off the ones you don't need:

```csharp
foreach (var material in _skinner.Materials)
{
    GPUSkinner.ConfigurePasses(material, shadowCaster: true, depthNormals: false,
        depthOnly: false, motionVectors: false, gBuffer: false);
}
```

---

## 3. Write a shader

Include `GPUSkinner.hlsl` and call `SkinVertex` in your vertex function. It needs the vertex ID and instance ID, and returns world space values directly, so skip the usual object-to-world transform.

```hlsl
#pragma target 4.5

#include "Packages/bap.vat/Runtime/Shaders/GPUSkinner.hlsl"

struct Attributes
{
    float3 positionOS : POSITION;
    float3 normalOS   : NORMAL;
    uint   vertexID   : SV_VertexID;
    uint   instanceID : SV_InstanceID;
};

Varyings vert(Attributes input)
{
    Varyings output;

    float3 positionWS, normalWS;
    SkinVertex(input.vertexID, input.instanceID, input.positionOS, input.normalOS, positionWS, normalWS);

    output.positionCS = TransformWorldToHClip(positionWS); // URP; use your pipeline's equivalent
    output.normalWS = normalWS;
    return output;
}
```

The package doesn't include a ready-made material shader, so you can match your project's look.

| Function | Returns |
| --- | --- |
| `SkinVertex(...)` | Skinned world space position and normal, with an overload that also gives the tangent. |
| `InstanceCustom(instanceID)` | The instance's `Custom` vector, free for your own data such as hit flash, dissolve or tint. |
| `InstanceSeed(instanceID)` | A stable random value per instance, from its position. |
| `InstanceObjectToWorld(instanceID)` | The instance's transform. |

---

## Limits

- **4 bone influences per vertex**, the same as Unity's default skinning.
- **8 animation slots per instance.**
- **Uniform scale only:** non-uniform scale will skew the normals.
- **Compute shaders required**, at shader model 4.5.

---

## Package contents

| Path | What it is |
| --- | --- |
| `Runtime/BakedGPUAnimation.cs` | The bake asset and its baked data. |
| `Runtime/GPUSkinner.cs` | The runtime renderer: buffers, blending and drawing. |
| `Runtime/GPUSkinnerInstance.cs` | Per-instance data: transform, 8 slots and `Custom`. |
| `Runtime/Shaders/GPUSkinner.hlsl` | Include this in your shaders. |
| `Runtime/Shaders/GPUSkinner_Blend.compute` | Blends each instance's clips into bone matrices. |
| `Runtime/Shaders/GPUSkinner_Common.hlsl` | Data layouts shared by the shaders. |
| `Editor/BakedGPUAnimationEditor.cs` | The inspector with the **Bake** button. |
