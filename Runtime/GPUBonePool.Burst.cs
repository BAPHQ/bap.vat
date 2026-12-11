using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace BAP.VAT
{
    // SampleBonesToWorld for one bone of many baked rigs at once, in a Burst job, for callers that pose an attachment
    // bone (a head) on every baked rig each frame. It reads only the skeleton's CPU rows, so the bone, every aim link
    // bone and every scale link bone must be one of its _cpuBoneNames.
    public sealed partial class GPUBonePool
    {
        [BurstCompile]
        private struct CpuBoneJob : IJobParallelFor
        {
            [ReadOnly] public NativeArray<GPUSkinnerInstance> Instances;
            [ReadOnly] public NativeArray<float4> Scales;
            [ReadOnly] public NativeArray<float4> CpuRows;
            [ReadOnly] public NativeArray<float> CpuMasks;
            [ReadOnly] public NativeArray<int> CpuBoneSlots;
            [ReadOnly] public NativeArray<int3> Clips;
            [ReadOnly] public NativeArray<GPUAimLink> Links;
            [ReadOnly] public NativeArray<int> BoneLinks;
            [ReadOnly] public NativeArray<GPUScaleLink> ScaleLinks;
            [ReadOnly] public NativeArray<int> BoneScaleLinks;
            [ReadOnly] public NativeArray<float4x4> InverseBindPoses;
            public int CpuFrameCount;
            public int CpuBoneCount;
            public int Bone;
            [WriteOnly] public NativeArray<float4x4> BoneToWorld;

            public void Execute(int index)
            {
                var instance = Instances[index];
                var skin = AimedSkin(instance, Bone);
                var scaleLink = BoneScaleLinks[Bone];

                if (scaleLink >= 0)
                {
                    var link = ScaleLinks[scaleLink];
                    var scale = Scales[index][(int)link.Channel];
                    var pivot = math.transform(AimedSkin(instance, (int)link.Bone), ((float4)link.PivotRest).xyz);
                    skin = math.mul(float4x4.Translate(pivot), math.mul(float4x4.Scale(scale), math.mul(float4x4.Translate(-pivot), skin)));
                }

                BoneToWorld[index] = math.mul(skin, InverseBindPoses[Bone]);
            }

            private float4x4 AimedSkin(in GPUSkinnerInstance instance, int bone)
            {
                var skin = Sample(instance, bone);
                var link = BoneLinks[bone];
                return link >= 0 ? math.mul(TurnThrough(instance, link), skin) : skin;
            }

            // The aim turn of links 0..last, as AimTurns builds it
            private float4x4 TurnThrough(in GPUSkinnerInstance instance, int last)
            {
                var aim = (float4)instance.Custom;
                var turn = float4x4.identity;

                if (aim.w <= 0f)
                {
                    return turn;
                }

                for (var k = 0; k <= last; k++)
                {
                    var link = Links[k];
                    var bone = math.mul(turn, Sample(instance, (int)link.Bone));
                    var pivot = math.transform(bone, ((float4)link.PivotRest).xyz);
                    var forward = math.normalize(math.rotate(bone, new float3(0f, 0f, 1f)));
                    var wanted = math.normalize(aim.xyz - pivot);
                    var axis = math.cross(forward, wanted);
                    var length = math.length(axis);

                    if (length > 1e-5f)
                    {
                        var angle = math.acos(math.clamp(math.dot(forward, wanted), -1f, 1f));
                        angle = math.min(angle, link.MaxAngle) * link.Weight * math.saturate(aim.w);
                        var rotation = new float4x4(quaternion.AxisAngle(axis / length, angle), float3.zero);
                        turn = math.mul(math.mul(float4x4.Translate(pivot), math.mul(rotation, float4x4.Translate(-pivot))), turn);
                    }
                }

                return turn;
            }

            // BakedGPUAnimation.SampleCpuBone
            private float4x4 Sample(in GPUSkinnerInstance instance, int bone)
            {
                var slotOfBone = CpuBoneSlots[bone];
                var rows = slotOfBone * CpuFrameCount * 3;
                float4 row0 = default, row1 = default, row2 = default;
                var remaining = 1f;

                for (var slot = GPUSkinnerInstance.SLOT_COUNT - 1; slot >= 0; slot--)
                {
                    var lane = slot & 3;
                    var weight = (slot < 4 ? (float4)instance.Weight0 : (float4)instance.Weight1)[lane];

                    if (weight <= 0.001f)
                    {
                        continue;
                    }

                    var clip = (int)(slot < 4 ? (float4)instance.Index0 : (float4)instance.Index1)[lane];
                    var time = (slot < 4 ? (float4)instance.Time0 : (float4)instance.Time1)[lane];
                    var influence = weight * CpuMasks[clip * CpuBoneCount + slotOfBone];
                    var w = influence * remaining;

                    if (w > 0.001f)
                    {
                        FramePair(Clips[clip], time, out var frameA, out var frameB, out var t);
                        var a = rows + frameA * 3;
                        var b = rows + frameB * 3;
                        row0 += (CpuRows[a] * (1f - t) + CpuRows[b] * t) * w;
                        row1 += (CpuRows[a + 1] * (1f - t) + CpuRows[b + 1] * t) * w;
                        row2 += (CpuRows[a + 2] * (1f - t) + CpuRows[b + 2] * t) * w;
                    }

                    remaining *= 1f - influence;
                }

                var blended = new float4x4(
                    row0.x, row0.y, row0.z, row0.w,
                    row1.x, row1.y, row1.z, row1.w,
                    row2.x, row2.y, row2.z, row2.w,
                    0f, 0f, 0f, 1f);
                return math.mul((float4x4)instance.ObjectToWorld, blended);
            }

            // BakedGPUAnimation.GetFramePair, with clip as (start frame, frame count, loop)
            private static void FramePair(int3 clip, float time, out int frameA, out int frameB, out float t)
            {
                var loop = clip.z != 0;
                var frameCount = (float)clip.y;
                var position = time * (loop ? frameCount : frameCount - 1f);
                var frame = math.min(math.floor(position), frameCount - 1f);
                var next = frame + 1f;
                next = loop ? next >= frameCount ? 0f : next : math.min(next, frameCount - 1f);
                t = math.saturate(position - frame);
                frameA = clip.x + (int)frame;
                frameB = clip.x + (int)next;
            }
        }

        private NativeArray<float4> _cpuRowsNative;
        private NativeArray<float> _cpuMasksNative;
        private NativeArray<int> _cpuBoneSlotsNative;
        private NativeArray<int3> _clipsNative;
        private NativeArray<GPUAimLink> _linksNative;
        private NativeArray<int> _boneLinksNative;
        private NativeArray<GPUScaleLink> _scaleLinksNative;
        private NativeArray<int> _boneScaleLinksNative;
        private NativeArray<float4x4> _inverseBindPosesNative;
        private NativeList<GPUSkinnerInstance> _batchInstances;
        private NativeList<float4> _batchScales;

        // Bone to world of bone for each of rigs (all baked), into boneToWorld, as SampleBonesToWorld gives it. The job
        // reads copies of the rigs taken here, so the caller may change Rigs once this returns; complete the handle
        // before reading boneToWorld or calling this again.
        public JobHandle ScheduleCpuBone(int bone, NativeArray<int> rigs, NativeArray<float4x4> boneToWorld)
        {
            OpenBatch();
            _batchInstances.Clear();
            _batchScales.Clear();

            for (var k = 0; k < rigs.Length; k++)
            {
                _batchInstances.Add(Rigs[rigs[k]]);
                _batchScales.Add(Scales[rigs[k]]);
            }

            return new CpuBoneJob
            {
                Instances = _batchInstances.AsArray(),
                Scales = _batchScales.AsArray(),
                CpuRows = _cpuRowsNative,
                CpuMasks = _cpuMasksNative,
                CpuBoneSlots = _cpuBoneSlotsNative,
                Clips = _clipsNative,
                Links = _linksNative,
                BoneLinks = _boneLinksNative,
                ScaleLinks = _scaleLinksNative,
                BoneScaleLinks = _boneScaleLinksNative,
                InverseBindPoses = _inverseBindPosesNative,
                CpuFrameCount = _skeleton.CpuFrameCount,
                CpuBoneCount = _skeleton.CpuBoneCount,
                Bone = bone,
                BoneToWorld = boneToWorld,
            }.Schedule(rigs.Length, 32);
        }

        // Copies the skeleton's rows and the links into native arrays the first time a batch runs
        private void OpenBatch()
        {
            if (_cpuRowsNative.IsCreated)
            {
                return;
            }

            _cpuRowsNative = new NativeArray<float4>(_skeleton.CpuRows.Length, Allocator.Persistent);
            for (var k = 0; k < _cpuRowsNative.Length; k++)
            {
                _cpuRowsNative[k] = _skeleton.CpuRows[k];
            }

            _cpuMasksNative = new NativeArray<float>(_skeleton.CpuMasks, Allocator.Persistent);
            _cpuBoneSlotsNative = new NativeArray<int>(_skeleton.BoneCount, Allocator.Persistent);
            for (var bone = 0; bone < _skeleton.BoneCount; bone++)
            {
                _cpuBoneSlotsNative[bone] = _skeleton.HasCpuRows(bone) ? _skeleton.CpuBoneSlot(bone) : -1;
            }

            var metaData = _skeleton.MetaData;
            _clipsNative = new NativeArray<int3>(metaData.Length, Allocator.Persistent);
            for (var k = 0; k < metaData.Length; k++)
            {
                _clipsNative[k] = new int3(metaData[k].StartFrame, metaData[k].FrameCount, metaData[k].Loop ? 1 : 0);
            }

            _linksNative = new NativeArray<GPUAimLink>(_links, Allocator.Persistent);
            _boneLinksNative = new NativeArray<int>(_boneLinks, Allocator.Persistent);
            _scaleLinksNative = new NativeArray<GPUScaleLink>(_scaleLinks, Allocator.Persistent);
            _boneScaleLinksNative = new NativeArray<int>(_boneScaleLinks, Allocator.Persistent);
            _inverseBindPosesNative = new NativeArray<float4x4>(_inverseBindPoses.Length, Allocator.Persistent);
            for (var k = 0; k < _inverseBindPoses.Length; k++)
            {
                _inverseBindPosesNative[k] = _inverseBindPoses[k];
            }

            _batchInstances = new NativeList<GPUSkinnerInstance>(Capacity, Allocator.Persistent);
            _batchScales = new NativeList<float4>(Capacity, Allocator.Persistent);
        }

        private void DisposeBatch()
        {
            if (!_cpuRowsNative.IsCreated)
            {
                return;
            }

            _cpuRowsNative.Dispose();
            _cpuMasksNative.Dispose();
            _cpuBoneSlotsNative.Dispose();
            _clipsNative.Dispose();
            _linksNative.Dispose();
            _boneLinksNative.Dispose();
            _scaleLinksNative.Dispose();
            _boneScaleLinksNative.Dispose();
            _inverseBindPosesNative.Dispose();
            _batchInstances.Dispose();
            _batchScales.Dispose();
        }
    }
}
