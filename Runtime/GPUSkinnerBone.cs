using System.Runtime.InteropServices;
using UnityEngine;

namespace BAP.VAT
{
    // A bone's skinning matrix, top three rows. Matches GPUSkinnerBone in GPUSkinner_Common.hlsl.
    [StructLayout(LayoutKind.Sequential)]
    public struct GPUSkinnerBone
    {
        public Vector4 Row0;
        public Vector4 Row1;
        public Vector4 Row2;
    }
}
