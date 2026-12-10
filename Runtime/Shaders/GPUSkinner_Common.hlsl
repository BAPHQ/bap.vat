#ifndef GPU_SKINNER_COMMON_INCLUDED
#define GPU_SKINNER_COMMON_INCLUDED

// Shared by the bone blend compute pass and the skinner shaders. Layouts match GPUSkinner's buffers.

// One drawn instance, GPUSkinnerInstance on the CPU
struct GPUSkinnerInstance
{
    float4x4 objectToWorld;
    // Eight animation slots (slot i is [i / 4][i % 4]), blended 7 → 0: each higher slot overrides the ones below by
    // its weight and clip mask
    float4 time[2];   // normalised clip time per slot
    float4 index[2];  // baked clip index per slot
    float4 weight[2]; // slot weight
    float4 custom;    // free per instance data for the materials' shaders, see InstanceCustom
};

// A blended bone's skinning matrix, bind pose to world space (objectToWorld applied), top three rows
struct GPUSkinnerBone
{
    float4 row0;
    float4 row1;
    float4 row2;
};

// One link of a bone pool's aim constraint (GPUBonePool.AimLink): the bone turns its rest forward (+Z of the baked
// skeleton) toward the rig's aim target, by up to maxAngle radians times weight. Links run root to tip.
struct GPUAimLink
{
    uint bone;
    float weight;
    float maxAngle;
    float pad;
    float4 pivotRest; // the bone's origin in the skeleton's rest space
};

#endif
