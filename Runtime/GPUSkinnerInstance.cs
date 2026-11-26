using System.Runtime.InteropServices;
using UnityEngine;

namespace BAP.VAT
{
    // One drawn instance of a GPU skinned mesh. Matches GPUSkinnerInstance in GPUSkinner_Common.hlsl.
    [StructLayout(LayoutKind.Sequential)]
    public struct GPUSkinnerInstance
    {
        public const int SLOT_COUNT = 8;
        public const int STRIDE = 176;

        public Matrix4x4 ObjectToWorld;
        // Eight animation slots, blended 7 → 0: each higher slot overrides the ones below by its weight and clip mask.
        // Slots 0-3 are in the first vector of each pair, 4-7 in the second. Set them with SetSlot.
        public Vector4 Time0;   // normalised clip time per slot
        public Vector4 Time1;
        public Vector4 Index0;  // baked clip index per slot
        public Vector4 Index1;
        public Vector4 Weight0; // slot weight
        public Vector4 Weight1;
        // Free per instance data for the materials' shaders (InstanceCustom in GPUSkinner.hlsl), e.g. hit flash or dissolve
        public Vector4 Custom;

        public void SetSlot(int slot, int index, float time, float weight)
        {
            if (slot < 4)
            {
                Time0[slot] = time;
                Index0[slot] = index;
                Weight0[slot] = weight;
            }
            else
            {
                Time1[slot - 4] = time;
                Index1[slot - 4] = index;
                Weight1[slot - 4] = weight;
            }
        }

        public void GetSlot(int slot, out int index, out float time, out float weight)
        {
            if (slot < 4)
            {
                time = Time0[slot];
                index = (int) Index0[slot];
                weight = Weight0[slot];
            }
            else
            {
                time = Time1[slot - 4];
                index = (int) Index1[slot - 4];
                weight = Weight1[slot - 4];
            }
        }

        public void ClearSlots()
        {
            Time0 = Time1 = Index0 = Index1 = Weight0 = Weight1 = Vector4.zero;
        }
    }
}
