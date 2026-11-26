Baked GPU animation (vertex animation textures). Bakes a skinned mesh's clips into bone matrix textures, then draws many instances with GPU skinning, blending up to eight masked animation slots per instance.

**Bake.** Create `BAP/VAT/Baked GPU Animation`, assign the target prefab (with a `SkinnedMeshRenderer`) and the clips, each with an optional `AvatarMask`, then press **Bake**. The baked mesh and textures are saved as sub-assets.

**Draw.** Create a `GPUSkinner` with the baked animation, `Runtime/Shaders/GPUSkinner_Blend.compute` and one material per submesh. Each frame, fill `Instances` (`ObjectToWorld`, plus `SetSlot(slot, clip, normalisedTime, weight)`) and call `Render(count, worldBounds)`. Higher slots override lower ones by their weight and clip mask. `BakedGPUAnimation.SampleBones` gives the same pose on the CPU, for example to hand it to a ragdoll.

**Shaders.** Include `Packages/bap.vat/Runtime/Shaders/GPUSkinner.hlsl` and call `SkinVertex(SV_VertexID, SV_InstanceID, ...)` in the vertex stage. `InstanceCustom` reads the free per-instance `Custom` vector, and `InstanceSeed` gives a stable per-instance random value.
