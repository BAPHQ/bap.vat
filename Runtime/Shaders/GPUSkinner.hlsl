#ifndef GPU_SKINNER_INCLUDED
#define GPU_SKINNER_INCLUDED

// Vertex side of the GPU skinner, include it from a material's shader:
//   #include "Packages/bap.vat/Runtime/Shaders/GPUSkinner.hlsl"
// GPUSkinner_Blend.compute has already blended each instance's animation slots into world space bone matrices, so
// skinning reads four of them per vertex. Drawn by GPUSkinner with Graphics.RenderMeshPrimitives: SV_InstanceID (and
// SV_VertexID) index the instance and bone buffers. Object scale is assumed uniform, so the bone matrices' upper 3x3
// also carries normals.
//
// Blend shapes are optional and cost nothing when unused. To support them, the material's shader declares
//   #pragma multi_compile_local _ BAP_VAT_BLENDSHAPES
// and GPUSkinner turns the keyword on when the asset baked blend shapes. SkinVertex then applies them itself.

#include "GPUSkinner_Common.hlsl"

StructuredBuffer<GPUSkinnerInstance> instance_data;
StructuredBuffer<GPUSkinnerBone> bone_matrices;

// Per vertex bone indices and weights (four influences), one texel per vertex
Texture2D<float4> bone_lookup_tex;
Texture2D<float4> bone_weight_tex;

// Set by GPUSkinner. Kept out of UnityPerMaterial: they aren't material properties.
uint bone_count;
uint bone_tex_size;

#ifdef BAP_VAT_BLENDSHAPES

// Per vertex (offset, count) into the delta list, same layout as the bone textures (one texel per vertex)
Texture2D<float4> shape_range_tex;
// Sparse deltas, three texels per entry: (position delta, compact shape index), normal delta, tangent delta
Texture2D<float4> shape_delta_tex;
// Blended weight per (instance, shape), written by GPUSkinner_Blend's BlendShapes kernel
StructuredBuffer<float> shape_weights;

uint shape_count;
uint shape_delta_tex_size;

float4 LoadShapeDelta(uint index)
{
    return shape_delta_tex.Load(int3(index % shape_delta_tex_size, index / shape_delta_tex_size, 0));
}

uint2 GetShapeRange(uint vertexID)
{
    float2 range = shape_range_tex.Load(int3(vertexID % bone_tex_size, vertexID / bone_tex_size, 0)).xy;
    return uint2((uint)range.x, (uint)range.y);
}

// Adds the vertex's weighted blend shape deltas, in bind pose (before skinning). Only the shapes that move the vertex
// are visited, so vertices no shape touches cost a single texel read.
void ApplyBlendShapes(uint vertexID, uint instanceID, inout float3 positionOS, inout float3 normalOS)
{
    uint2 range = GetShapeRange(vertexID);
    uint weightBase = instanceID * shape_count;

    [loop]
    for (uint e = range.x; e < range.x + range.y; e++)
    {
        float4 position = LoadShapeDelta(e * 3);
        float w = shape_weights[weightBase + (uint)position.w];

        if (w != 0)
        {
            positionOS += position.xyz * w;
            normalOS += LoadShapeDelta(e * 3 + 1).xyz * w;
        }
    }
}

void ApplyBlendShapes(uint vertexID, uint instanceID, inout float3 positionOS, inout float3 normalOS, inout float3 tangentOS)
{
    uint2 range = GetShapeRange(vertexID);
    uint weightBase = instanceID * shape_count;

    [loop]
    for (uint e = range.x; e < range.x + range.y; e++)
    {
        float4 position = LoadShapeDelta(e * 3);
        float w = shape_weights[weightBase + (uint)position.w];

        if (w != 0)
        {
            positionOS += position.xyz * w;
            normalOS += LoadShapeDelta(e * 3 + 1).xyz * w;
            tangentOS += LoadShapeDelta(e * 3 + 2).xyz * w;
        }
    }
}

// The instance's blended weight for a baked shape (BakedGPUAnimation.BlendShapeNames order), for effects
float InstanceBlendShapeWeight(uint instanceID, uint shape)
{
    return shape_weights[instanceID * shape_count + shape];
}

#endif

float3x4 GetSkinBone(uint instanceID, uint bone)
{
    GPUSkinnerBone b = bone_matrices[instanceID * bone_count + bone];
    return float3x4(b.row0, b.row1, b.row2);
}

// The vertex's four bones blended by its weights: bind pose to world space
float3x4 GetSkinMatrix(uint vertexID, uint instanceID)
{
    int2 texel = int2(vertexID % bone_tex_size, vertexID / bone_tex_size);
    float4 bones = bone_lookup_tex.Load(int3(texel, 0));
    float4 weights = bone_weight_tex.Load(int3(texel, 0));

    return GetSkinBone(instanceID, (uint)bones.x) * weights.x +
           GetSkinBone(instanceID, (uint)bones.y) * weights.y +
           GetSkinBone(instanceID, (uint)bones.z) * weights.z +
           GetSkinBone(instanceID, (uint)bones.w) * weights.w;
}

void SkinVertex(uint vertexID, uint instanceID, float3 positionOS, float3 normalOS, out float3 positionWS, out float3 normalWS)
{
#ifdef BAP_VAT_BLENDSHAPES
    ApplyBlendShapes(vertexID, instanceID, positionOS, normalOS);
#endif
    float3x4 m = GetSkinMatrix(vertexID, instanceID);
    positionWS = mul(m, float4(positionOS, 1.0));
    normalWS = normalize(mul((float3x3)m, normalOS));
}

void SkinVertex(uint vertexID, uint instanceID, float3 positionOS, float3 normalOS, float3 tangentOS,
    out float3 positionWS, out float3 normalWS, out float3 tangentWS)
{
#ifdef BAP_VAT_BLENDSHAPES
    ApplyBlendShapes(vertexID, instanceID, positionOS, normalOS, tangentOS);
#endif
    float3x4 m = GetSkinMatrix(vertexID, instanceID);
    positionWS = mul(m, float4(positionOS, 1.0));
    normalWS = normalize(mul((float3x3)m, normalOS));
    tangentWS = normalize(mul((float3x3)m, tangentOS));
}

// GPUSkinnerInstance.Custom, whatever the caller packed in
float4 InstanceCustom(uint instanceID)
{
    return instance_data[instanceID].custom;
}

float4x4 InstanceObjectToWorld(uint instanceID)
{
    return instance_data[instanceID].objectToWorld;
}

// Per instance seed from its world position. Not the instance ID: that's the slot in the draw, which shifts as
// instances come and go and makes per instance patterns jump. A still instance keeps its seed.
float InstanceSeed(uint instanceID)
{
    float4x4 m = instance_data[instanceID].objectToWorld;
    return dot(float2(m._m03, m._m23), float2(0.37, 0.61));
}

#endif
