#ifndef GPU_BONE_POOL_INCLUDED
#define GPU_BONE_POOL_INCLUDED

// Vertex side of GPUBonePool, include it from a material's shader:
//   #include "Packages/bap.vat/Runtime/Shaders/GPUBonePool.hlsl"
// Unlike GPUSkinner, the pool doesn't draw: any renderer (a MeshRenderer, so batching and culling stay the pipeline's)
// skins its mesh from the pool's bone buffer. The mesh carries its own four bone indices (into the pool skeleton's bone
// order) and weights per vertex, in whatever channels the caller picked, and the renderer says which rig it follows.
// Bone matrices go from the skeleton's rest space to world space. Object scale is assumed uniform.

#include "GPUSkinner_Common.hlsl"

// Set globally by GPUBonePool.Update
StructuredBuffer<GPUSkinnerBone> bap_vat_pool_bones;
uint bap_vat_pool_bone_count;

float3x4 GetPoolBone(uint rig, uint bone)
{
    GPUSkinnerBone b = bap_vat_pool_bones[rig * bap_vat_pool_bone_count + bone];
    return float3x4(b.row0, b.row1, b.row2);
}

// The vertex's four bones blended by its weights: rest space to world space
float3x4 GetPoolSkinMatrix(uint rig, float4 bones, float4 weights)
{
    return GetPoolBone(rig, (uint)bones.x) * weights.x +
           GetPoolBone(rig, (uint)bones.y) * weights.y +
           GetPoolBone(rig, (uint)bones.z) * weights.z +
           GetPoolBone(rig, (uint)bones.w) * weights.w;
}

// positionRest etc. are the vertex in the skeleton's rest space
void SkinPoolVertex(uint rig, float4 bones, float4 weights, float3 positionRest, float3 normalRest, float3 tangentRest,
    out float3 positionWS, out float3 normalWS, out float3 tangentWS)
{
    float3x4 m = GetPoolSkinMatrix(rig, bones, weights);
    positionWS = mul(m, float4(positionRest, 1.0));
    normalWS = normalize(mul((float3x3)m, normalRest));
    tangentWS = normalize(mul((float3x3)m, tangentRest));
}

#endif
