using System;
using System.Collections.Generic;
using UnityEngine;

namespace BAP.VAT
{
    // World space bone matrices for many rigs of one baked skeleton (BakedGPUAnimation with a skeleton root), in one
    // global buffer any shader can skin from (GPUBonePool.hlsl). It draws nothing: each character's meshes are ordinary
    // renderers that name their rig, so a character made of several meshes blends its skeleton once.
    //
    // A rig is either baked or live:
    //   baked: fill Rigs[rig] (ObjectToWorld, slots, and Custom = aim target xyz and weight w), the blend pass poses it;
    //   live:  SetLive(rig, skin) hands it a pose from the CPU (an Animator with IK, say) and the blend pass leaves it.
    // Call Update once a frame after the rigs are filled and before anything draws.
    public sealed class GPUBonePool : IDisposable
    {
        private const int THREAD_GROUP_SIZE = 64;
        private const int CLIP_STRIDE = 16;
        private const int BONE_STRIDE = 48;
        private const int AIM_LINK_STRIDE = 32;

        private static readonly int INSTANCE_DATA = Shader.PropertyToID("instance_data");
        private static readonly int CLIP_DATA = Shader.PropertyToID("clip_data");
        private static readonly int BONE_MATRICES = Shader.PropertyToID("bone_matrices");
        private static readonly int TRANSFORM_TEX = Shader.PropertyToID("transform_tex");
        private static readonly int BONE_MASK_TEX = Shader.PropertyToID("bone_mask_tex");
        private static readonly int INSTANCE_COUNT = Shader.PropertyToID("instance_count");
        private static readonly int BONE_COUNT = Shader.PropertyToID("bone_count");
        private static readonly int TRANSFORM_TEX_SIZE = Shader.PropertyToID("transform_tex_size");
        private static readonly int MASK_TEX_SIZE = Shader.PropertyToID("mask_tex_size");
        private static readonly int SKIP_UNWEIGHTED = Shader.PropertyToID("skip_unweighted");
        private static readonly int AIM_LINKS = Shader.PropertyToID("aim_links");
        private static readonly int BONE_LINKS = Shader.PropertyToID("bone_links");
        private static readonly int AIM_TURNS = Shader.PropertyToID("aim_turns");
        private static readonly int AIM_LINK_COUNT = Shader.PropertyToID("aim_link_count");
        private static readonly int POOL_BONES = Shader.PropertyToID("bap_vat_pool_bones");
        private static readonly int POOL_BONE_COUNT = Shader.PropertyToID("bap_vat_pool_bone_count");

        // One link of the aim constraint, by bone name. Links run root to tip (neck, then head): each turns the bone's
        // rest forward (+Z of the skeleton) toward the rig's target by up to MaxAngle degrees times Weight, and carries
        // every bone under it along.
        [Serializable]
        public struct AimLink
        {
            public string Bone;
            [Range(0f, 1f)] public float Weight;
            [Range(0f, 180f)] public float MaxAngle;
        }

        private struct GPUAimLink
        {
            public uint Bone;
            public float Weight;
            public float MaxAngle;
            public float Pad;
            public Vector4 PivotRest;
        }

        private readonly BakedGPUAnimation _skeleton;
        private readonly ComputeShader _blendShader;
        private readonly int _blendKernel;
        private readonly int _aimKernel;
        private readonly int _applyAimKernel;
        private readonly GPUAimLink[] _links;
        private readonly int[] _boneLinks;
        private readonly Stack<int> _free = new();
        private readonly bool[] _live;
        private readonly GPUSkinnerBone[] _liveBones;
        private readonly List<int> _liveDirty = new();
        private GraphicsBuffer _rigBuffer;
        private GraphicsBuffer _clipBuffer;
        private GraphicsBuffer _boneBuffer;
        private GraphicsBuffer _linkBuffer;
        private GraphicsBuffer _boneLinkBuffer;
        private GraphicsBuffer _turnBuffer;
        private int _highWater;

        public BakedGPUAnimation Skeleton => _skeleton;
        public int Capacity { get; }
        // Baked rigs' animation, filled by the caller each frame. Custom is the aim target (xyz, world) and weight (w).
        public GPUSkinnerInstance[] Rigs { get; }

        public GPUBonePool(BakedGPUAnimation skeleton, ComputeShader blendShader, int capacity, AimLink[] aimLinks)
        {
            _skeleton = skeleton;
            _blendShader = blendShader;
            _blendKernel = blendShader.FindKernel(GPUSkinner.KERNEL);
            _aimKernel = blendShader.FindKernel("AimLinks");
            _applyAimKernel = blendShader.FindKernel("ApplyAim");
            Capacity = capacity;
            Rigs = new GPUSkinnerInstance[capacity];
            _live = new bool[capacity];
            _liveBones = new GPUSkinnerBone[capacity * skeleton.BoneCount];

            for (var i = capacity - 1; i >= 0; i--)
            {
                _free.Push(i);
            }

            var metaData = skeleton.MetaData;
            var clips = new Vector4[metaData.Length];

            for (var i = 0; i < metaData.Length; i++)
            {
                clips[i] = new Vector4(metaData[i].StartFrame, metaData[i].FrameCount, metaData[i].Loop ? 1f : 0f, 0f);
            }

            _clipBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(clips.Length, 1), CLIP_STRIDE);
            _clipBuffer.SetData(clips);
            _rigBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, GPUSkinnerInstance.STRIDE);
            _boneBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity * skeleton.BoneCount, BONE_STRIDE);

            _links = ResolveLinks(skeleton, aimLinks);
            _boneLinks = LinkPerBone(skeleton, _links);
            _linkBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(_links.Length, 1), AIM_LINK_STRIDE);
            _linkBuffer.SetData(_links);
            _boneLinkBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, skeleton.BoneCount, sizeof(int));
            _boneLinkBuffer.SetData(_boneLinks);
            _turnBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(capacity * _links.Length, 1), BONE_STRIDE);
        }

        // A free rig, baked until SetLive is called. Throws when the pool is full.
        public int Claim()
        {
            var rig = _free.Pop();
            Rigs[rig] = default;
            Rigs[rig].ObjectToWorld = Matrix4x4.identity;
            _live[rig] = false;
            _highWater = Mathf.Max(_highWater, rig + 1);
            return rig;
        }

        public void Release(int rig)
        {
            Rigs[rig].ClearSlots();
            Rigs[rig].Custom = Vector4.zero;
            _live[rig] = false;
            _free.Push(rig);
        }

        // Poses a rig from the CPU this frame: skin[bone] is bone to world times the skeleton's bind pose, in the
        // skeleton's bone order. A live rig keeps no slots, so the blend pass leaves its bones alone.
        public void SetLive(int rig, Matrix4x4[] skin)
        {
            Rigs[rig].ClearSlots();
            Rigs[rig].Custom = Vector4.zero;
            _live[rig] = true;

            var boneCount = _skeleton.BoneCount;
            var start = rig * boneCount;

            for (var i = 0; i < boneCount; i++)
            {
                var m = skin[i];
                _liveBones[start + i] = new GPUSkinnerBone
                {
                    Row0 = m.GetRow(0),
                    Row1 = m.GetRow(1),
                    Row2 = m.GetRow(2)
                };
            }

            _liveDirty.Add(rig);
        }

        // Hands a rig back to the blend pass
        public void SetBaked(int rig)
        {
            _live[rig] = false;
        }

        public bool IsLive(int rig) => _live[rig];

        public void Update()
        {
            var count = _highWater;

            if (count == 0)
            {
                return;
            }

            var boneCount = _skeleton.BoneCount;

            for (var i = 0; i < _liveDirty.Count; i++)
            {
                var rig = _liveDirty[i];
                _boneBuffer.SetData(_liveBones, rig * boneCount, rig * boneCount, boneCount);
            }

            _liveDirty.Clear();
            _rigBuffer.SetData(Rigs, 0, 0, count);

            _blendShader.SetBuffer(_blendKernel, INSTANCE_DATA, _rigBuffer);
            _blendShader.SetBuffer(_blendKernel, CLIP_DATA, _clipBuffer);
            _blendShader.SetBuffer(_blendKernel, BONE_MATRICES, _boneBuffer);
            _blendShader.SetTexture(_blendKernel, TRANSFORM_TEX, _skeleton.TransformTexture);
            _blendShader.SetTexture(_blendKernel, BONE_MASK_TEX, _skeleton.BoneMaskTexture);
            _blendShader.SetInt(INSTANCE_COUNT, count);
            _blendShader.SetInt(BONE_COUNT, boneCount);
            _blendShader.SetInt(TRANSFORM_TEX_SIZE, _skeleton.TransformTexture.width);
            _blendShader.SetInt(MASK_TEX_SIZE, _skeleton.BoneMaskTexture.width);
            _blendShader.SetInt(SKIP_UNWEIGHTED, 1);
            _blendShader.Dispatch(_blendKernel, Groups(count * boneCount), 1, 1);

            if (_links.Length > 0)
            {
                _blendShader.SetInt(AIM_LINK_COUNT, _links.Length);
                _blendShader.SetBuffer(_aimKernel, INSTANCE_DATA, _rigBuffer);
                _blendShader.SetBuffer(_aimKernel, BONE_MATRICES, _boneBuffer);
                _blendShader.SetBuffer(_aimKernel, AIM_LINKS, _linkBuffer);
                _blendShader.SetBuffer(_aimKernel, AIM_TURNS, _turnBuffer);
                _blendShader.Dispatch(_aimKernel, Groups(count), 1, 1);

                _blendShader.SetBuffer(_applyAimKernel, INSTANCE_DATA, _rigBuffer);
                _blendShader.SetBuffer(_applyAimKernel, BONE_MATRICES, _boneBuffer);
                _blendShader.SetBuffer(_applyAimKernel, BONE_LINKS, _boneLinkBuffer);
                _blendShader.SetBuffer(_applyAimKernel, AIM_TURNS, _turnBuffer);
                _blendShader.Dispatch(_applyAimKernel, Groups(count * boneCount), 1, 1);
            }

            Shader.SetGlobalBuffer(POOL_BONES, _boneBuffer);
            Shader.SetGlobalInt(POOL_BONE_COUNT, boneCount);
        }

        // A baked rig's bone to world matrices for the given bones, aim included: the pose the GPU draws, for
        // attaching things to bones. Reads the baked textures on the CPU.
        public void SampleBonesToWorld(int rig, int[] bones, Matrix4x4[] boneToWorld)
        {
            var turns = AimTurns(rig);

            for (var i = 0; i < bones.Length; i++)
            {
                var bone = bones[i];
                var skin = _skeleton.SampleBone(Rigs[rig], bone);
                var link = _boneLinks[bone];

                if (link >= 0)
                {
                    skin = turns[link] * skin;
                }

                boneToWorld[i] = skin * _skeleton.BindPoses[bone].inverse;
            }
        }

        // The CPU side of AimLinks for one rig
        private Matrix4x4[] AimTurns(int rig)
        {
            var turns = new Matrix4x4[_links.Length];
            var aim = Rigs[rig].Custom;
            var turn = Matrix4x4.identity;

            for (var k = 0; k < _links.Length; k++)
            {
                if (aim.w > 0f)
                {
                    var link = _links[k];
                    var bone = turn * _skeleton.SampleBone(Rigs[rig], (int)link.Bone);
                    var pivot = bone.MultiplyPoint3x4(link.PivotRest);
                    var forward = bone.MultiplyVector(Vector3.forward).normalized;
                    var wanted = ((Vector3)aim - pivot).normalized;
                    var axis = Vector3.Cross(forward, wanted);

                    if (axis.magnitude > 1e-5f)
                    {
                        var angle = Mathf.Acos(Mathf.Clamp(Vector3.Dot(forward, wanted), -1f, 1f));
                        angle = Mathf.Min(angle, link.MaxAngle) * link.Weight * Mathf.Clamp01(aim.w);
                        var rotation = Quaternion.AngleAxis(angle * Mathf.Rad2Deg, axis.normalized);
                        var about = Matrix4x4.Translate(pivot) * Matrix4x4.Rotate(rotation) * Matrix4x4.Translate(-pivot);
                        turn = about * turn;
                    }
                }

                turns[k] = turn;
            }

            return turns;
        }

        private static GPUAimLink[] ResolveLinks(BakedGPUAnimation skeleton, AimLink[] aimLinks)
        {
            var links = new GPUAimLink[aimLinks?.Length ?? 0];

            for (var i = 0; i < links.Length; i++)
            {
                var bone = skeleton.FindBone(aimLinks[i].Bone);

                if (bone < 0)
                {
                    throw new ArgumentException($"Aim link bone '{aimLinks[i].Bone}' is not in {skeleton.name}.");
                }

                var pivot = skeleton.BindPoses[bone].inverse.GetColumn(3);
                links[i] = new GPUAimLink
                {
                    Bone = (uint)bone,
                    Weight = aimLinks[i].Weight,
                    MaxAngle = aimLinks[i].MaxAngle * Mathf.Deg2Rad,
                    PivotRest = new Vector4(pivot.x, pivot.y, pivot.z, 1f)
                };
            }

            return links;
        }

        // Each bone's deepest link above it (itself included), or -1
        private static int[] LinkPerBone(BakedGPUAnimation skeleton, GPUAimLink[] links)
        {
            var parents = skeleton.BoneParents;
            var result = new int[skeleton.BoneCount];

            for (var bone = 0; bone < result.Length; bone++)
            {
                result[bone] = -1;

                for (var at = bone; at >= 0 && result[bone] < 0; at = parents[at])
                {
                    result[bone] = Array.FindLastIndex(links, l => l.Bone == at);
                }
            }

            return result;
        }

        private static int Groups(int threads) => (threads + THREAD_GROUP_SIZE - 1) / THREAD_GROUP_SIZE;

        public void Dispose()
        {
            _rigBuffer?.Release();
            _clipBuffer?.Release();
            _boneBuffer?.Release();
            _linkBuffer?.Release();
            _boneLinkBuffer?.Release();
            _turnBuffer?.Release();
            _rigBuffer = null;
            _clipBuffer = null;
            _boneBuffer = null;
            _linkBuffer = null;
            _boneLinkBuffer = null;
            _turnBuffer = null;
        }
    }
}
