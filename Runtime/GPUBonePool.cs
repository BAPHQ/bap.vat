using System;
using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;

namespace BAP.VAT
{
    // World space bone matrices for many rigs of one baked skeleton (BakedGPUAnimation with a skeleton root), in one
    // global buffer any shader can skin from (GPUBonePool.hlsl). It draws nothing: each character's meshes are ordinary
    // renderers that name their rig, so a character made of several meshes blends its skeleton once.
    //
    // A rig is either baked or live:
    //   baked: fill Rigs[rig] (ObjectToWorld, slots, and Custom = aim target xyz and weight w), and Scales[rig] for its
    //          scale groups; the blend pass poses it;
    //   live:  SetLive(rig) marks it as posed from the CPU (an Animator with IK, say): the caller writes its skin matrices
    //          into LiveBones (from a transform job, say) and the blend pass leaves it.
    // SetShown(rig, false) stops posing a rig nothing draws (culled from sight, say): Update neither blends nor uploads
    // it, and its bones hold whatever they last were until it is shown again.
    // Call Update once a frame after the rigs are filled and before anything draws.
    public sealed partial class GPUBonePool : IDisposable
    {
        private const int THREAD_GROUP_SIZE = 64;
        private const int CLIP_STRIDE = 16;
        private const int BONE_STRIDE = 48;
        private const int AIM_LINK_STRIDE = 32;
        private const int SCALE_LINK_STRIDE = 32;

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
        private static readonly int SHOWN_RIGS = Shader.PropertyToID("shown_rigs");
        private static readonly int AIM_LINKS = Shader.PropertyToID("aim_links");
        private static readonly int BONE_LINKS = Shader.PropertyToID("bone_links");
        private static readonly int AIM_TURNS = Shader.PropertyToID("aim_turns");
        private static readonly int AIM_LINK_COUNT = Shader.PropertyToID("aim_link_count");
        private static readonly int RIG_SCALES = Shader.PropertyToID("rig_scales");
        private static readonly int SCALE_LINKS = Shader.PropertyToID("scale_links");
        private static readonly int BONE_SCALE_LINKS = Shader.PropertyToID("bone_scale_links");
        private static readonly int SCALE_PIVOTS = Shader.PropertyToID("scale_pivots");
        private static readonly int SCALE_LINK_COUNT = Shader.PropertyToID("scale_link_count");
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

        // A bone scaled uniformly about its own pivot, with every bone under it, by its channel of the rig's Scales
        // (proportions such as a bigger head or smaller hands). Bones that share a channel scale together.
        [Serializable]
        public struct ScaleLink
        {
            public string Bone;
            [Range(0, 3)] public int Channel;
        }

        private struct GPUScaleLink
        {
            public uint Bone;
            public uint Channel;
            public float Pad0;
            public float Pad1;
            public Vector4 PivotRest;
        }

        private readonly BakedGPUAnimation _skeleton;
        private readonly ComputeShader _blendShader;
        private readonly int _blendKernel;
        private readonly int _aimKernel;
        private readonly int _applyAimKernel;
        private readonly int _scalePivotsKernel;
        private readonly int _applyScaleKernel;
        private readonly GPUAimLink[] _links;
        private readonly int[] _boneLinks;
        private readonly GPUScaleLink[] _scaleLinks;
        private readonly int[] _boneScaleLinks;
        private readonly Matrix4x4[] _turnScratch;
        private readonly Matrix4x4[] _inverseBindPoses;

        // Bones sampled during one CPU sample call, so the aim, the bone and its scale pivot share one sample each
        private readonly Matrix4x4[] _sampleCache;
        private readonly int[] _sampleStamps;
        private int _sampleStamp;
        private BakedGPUAnimation.BoneSampler _sampler;
        private bool _samplerReady;
        private readonly Stack<int> _free = new();
        private readonly bool[] _live;
        private int _liveCount;
        private readonly bool[] _shown;
        private readonly int[] _shownRigs;
        private GraphicsBuffer _shownBuffer;
        private GraphicsBuffer _rigBuffer;
        private GraphicsBuffer _clipBuffer;
        private GraphicsBuffer _boneBuffer;
        private GraphicsBuffer _linkBuffer;
        private GraphicsBuffer _boneLinkBuffer;
        private GraphicsBuffer _turnBuffer;
        private GraphicsBuffer _scaleBuffer;
        private GraphicsBuffer _scaleLinkBuffer;
        private GraphicsBuffer _boneScaleLinkBuffer;
        private GraphicsBuffer _scalePivotBuffer;
        private int _highWater;

        public BakedGPUAnimation Skeleton => _skeleton;
        public int Capacity { get; }
        // Baked rigs' animation, filled by the caller each frame. Custom is the aim target (xyz, world) and weight (w).
        public GPUSkinnerInstance[] Rigs { get; }
        // Live rigs' skin matrices, rig * BoneCount + bone: bone to world times the skeleton's bind pose. Each Update
        // uploads the shown live rigs' ranges.
        public NativeArray<GPUSkinnerBone> LiveBones { get; }
        // Baked rigs' scale per channel of the scale links, 1 by default. Live rigs carry their own scale in LiveBones.
        public Vector4[] Scales { get; }

        public GPUBonePool(BakedGPUAnimation skeleton, ComputeShader blendShader, int capacity, AimLink[] aimLinks,
            ScaleLink[] scaleLinks = null)
        {
            _skeleton = skeleton;
            _blendShader = blendShader;
            _blendKernel = blendShader.FindKernel("BlendRigs");
            _aimKernel = blendShader.FindKernel("AimLinks");
            _applyAimKernel = blendShader.FindKernel("ApplyAim");
            _scalePivotsKernel = blendShader.FindKernel("ScalePivots");
            _applyScaleKernel = blendShader.FindKernel("ApplyScale");
            Capacity = capacity;
            Rigs = new GPUSkinnerInstance[capacity];
            Scales = new Vector4[capacity];
            _live = new bool[capacity];
            _shown = new bool[capacity];
            _shownRigs = new int[capacity];
            _shownBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, sizeof(int));
            LiveBones = new NativeArray<GPUSkinnerBone>(capacity * skeleton.BoneCount, Allocator.Persistent);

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
            _turnScratch = new Matrix4x4[_links.Length];
            _inverseBindPoses = new Matrix4x4[skeleton.BindPoses.Length];
            for (var k = 0; k < _inverseBindPoses.Length; k++)
            {
                _inverseBindPoses[k] = skeleton.BindPoses[k].inverse;
            }

            _sampleCache = new Matrix4x4[skeleton.BindPoses.Length];
            _sampleStamps = new int[skeleton.BindPoses.Length];

            _scaleLinks = ResolveScaleLinks(skeleton, scaleLinks);
            _boneScaleLinks = ScaleLinkPerBone(skeleton, _scaleLinks);
            _scaleBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, 16);
            _scaleLinkBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(_scaleLinks.Length, 1), SCALE_LINK_STRIDE);
            _scaleLinkBuffer.SetData(_scaleLinks);
            _boneScaleLinkBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, skeleton.BoneCount, sizeof(int));
            _boneScaleLinkBuffer.SetData(_boneScaleLinks);
            _scalePivotBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(capacity * _scaleLinks.Length, 1), 16);
        }

        // A free rig, baked until SetLive is called. Throws when the pool is full.
        public int Claim()
        {
            var rig = _free.Pop();
            Rigs[rig] = default;
            Rigs[rig].ObjectToWorld = Matrix4x4.identity;
            Scales[rig] = Vector4.one;
            _live[rig] = false;
            _shown[rig] = true;
            _highWater = Mathf.Max(_highWater, rig + 1);
            return rig;
        }

        public void Release(int rig)
        {
            SetBaked(rig);
            Rigs[rig].ClearSlots();
            Rigs[rig].Custom = Vector4.zero;
            _shown[rig] = false;
            _free.Push(rig);
        }

        public void SetShown(int rig, bool shown) => _shown[rig] = shown;

        public bool IsShown(int rig) => _shown[rig];

        // The rig's pose comes from LiveBones from now on. A live rig keeps no slots, so the blend pass leaves it alone.
        public void SetLive(int rig)
        {
            Rigs[rig].ClearSlots();
            Rigs[rig].Custom = Vector4.zero;
            Scales[rig] = Vector4.one;

            if (!_live[rig])
            {
                _live[rig] = true;
                _liveCount++;
            }
        }

        // Hands a rig back to the blend pass
        public void SetBaked(int rig)
        {
            if (_live[rig])
            {
                _live[rig] = false;
                _liveCount--;
            }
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
            var shownCount = 0;

            for (var rig = 0; rig < count; rig++)
            {
                if (_shown[rig])
                {
                    _shownRigs[shownCount++] = rig;
                }
            }

            if (_liveCount > 0)
            {
                UploadShownLiveBones(count, boneCount);
            }

            Shader.SetGlobalBuffer(POOL_BONES, _boneBuffer);
            Shader.SetGlobalInt(POOL_BONE_COUNT, boneCount);

            if (shownCount == 0)
            {
                return;
            }

            _shownBuffer.SetData(_shownRigs, 0, 0, shownCount);
            _rigBuffer.SetData(Rigs, 0, 0, count);
            _blendShader.SetBuffer(_blendKernel, SHOWN_RIGS, _shownBuffer);
            _blendShader.SetBuffer(_aimKernel, SHOWN_RIGS, _shownBuffer);
            _blendShader.SetBuffer(_applyAimKernel, SHOWN_RIGS, _shownBuffer);
            _blendShader.SetBuffer(_scalePivotsKernel, SHOWN_RIGS, _shownBuffer);
            _blendShader.SetBuffer(_applyScaleKernel, SHOWN_RIGS, _shownBuffer);

            _blendShader.SetBuffer(_blendKernel, INSTANCE_DATA, _rigBuffer);
            _blendShader.SetBuffer(_blendKernel, CLIP_DATA, _clipBuffer);
            _blendShader.SetBuffer(_blendKernel, BONE_MATRICES, _boneBuffer);
            _blendShader.SetTexture(_blendKernel, TRANSFORM_TEX, _skeleton.TransformTexture);
            _blendShader.SetTexture(_blendKernel, BONE_MASK_TEX, _skeleton.BoneMaskTexture);
            _blendShader.SetInt(INSTANCE_COUNT, shownCount);
            _blendShader.SetInt(BONE_COUNT, boneCount);
            _blendShader.SetInt(TRANSFORM_TEX_SIZE, _skeleton.TransformTexture.width);
            _blendShader.SetInt(MASK_TEX_SIZE, _skeleton.BoneMaskTexture.width);
            _blendShader.SetInt(SKIP_UNWEIGHTED, 1);
            _blendShader.Dispatch(_blendKernel, Groups(shownCount * boneCount), 1, 1);

            if (_links.Length > 0)
            {
                _blendShader.SetInt(AIM_LINK_COUNT, _links.Length);
                _blendShader.SetBuffer(_aimKernel, INSTANCE_DATA, _rigBuffer);
                _blendShader.SetBuffer(_aimKernel, BONE_MATRICES, _boneBuffer);
                _blendShader.SetBuffer(_aimKernel, AIM_LINKS, _linkBuffer);
                _blendShader.SetBuffer(_aimKernel, AIM_TURNS, _turnBuffer);
                _blendShader.Dispatch(_aimKernel, Groups(shownCount), 1, 1);

                _blendShader.SetBuffer(_applyAimKernel, INSTANCE_DATA, _rigBuffer);
                _blendShader.SetBuffer(_applyAimKernel, BONE_MATRICES, _boneBuffer);
                _blendShader.SetBuffer(_applyAimKernel, BONE_LINKS, _boneLinkBuffer);
                _blendShader.SetBuffer(_applyAimKernel, AIM_TURNS, _turnBuffer);
                _blendShader.Dispatch(_applyAimKernel, Groups(shownCount * boneCount), 1, 1);
            }

            // After the aim, so a scaled head grows about where it turned to. Pivots first: scaling rewrites the
            // pivot bones that other threads would read.
            if (_scaleLinks.Length > 0)
            {
                _scaleBuffer.SetData(Scales, 0, 0, count);
                _blendShader.SetInt(SCALE_LINK_COUNT, _scaleLinks.Length);
                _blendShader.SetBuffer(_scalePivotsKernel, BONE_MATRICES, _boneBuffer);
                _blendShader.SetBuffer(_scalePivotsKernel, SCALE_LINKS, _scaleLinkBuffer);
                _blendShader.SetBuffer(_scalePivotsKernel, SCALE_PIVOTS, _scalePivotBuffer);
                _blendShader.Dispatch(_scalePivotsKernel, Groups(shownCount * _scaleLinks.Length), 1, 1);

                _blendShader.SetBuffer(_applyScaleKernel, BONE_MATRICES, _boneBuffer);
                _blendShader.SetBuffer(_applyScaleKernel, RIG_SCALES, _scaleBuffer);
                _blendShader.SetBuffer(_applyScaleKernel, SCALE_LINKS, _scaleLinkBuffer);
                _blendShader.SetBuffer(_applyScaleKernel, BONE_SCALE_LINKS, _boneScaleLinkBuffer);
                _blendShader.SetBuffer(_applyScaleKernel, SCALE_PIVOTS, _scalePivotBuffer);
                _blendShader.Dispatch(_applyScaleKernel, Groups(shownCount * boneCount), 1, 1);
            }
        }

        // One upload per run of neighbouring shown live rigs: hidden and baked rigs' bones are left as they are.
        private void UploadShownLiveBones(int count, int boneCount)
        {
            var rig = 0;

            while (rig < count)
            {
                if (!_live[rig] || !_shown[rig])
                {
                    rig++;
                    continue;
                }

                var start = rig;

                while (rig < count && _live[rig] && _shown[rig])
                {
                    rig++;
                }

                _boneBuffer.SetData(LiveBones, start * boneCount, start * boneCount, (rig - start) * boneCount);
            }
        }

        // A baked rig's bone to world matrices for the given bones, aim and scale included: the pose the GPU draws, for
        // attaching things to bones. Reads the baked textures on the CPU.
        public void SampleBonesToWorld(int rig, int[] bones, Matrix4x4[] boneToWorld)
        {
            _sampleStamp++;
            _samplerReady = false;
            var turns = AimTurns(rig);

            for (var i = 0; i < bones.Length; i++)
            {
                var bone = bones[i];
                var skin = AimedSkin(rig, bone, turns);
                var scaleLink = _boneScaleLinks[bone];

                if (scaleLink >= 0)
                {
                    var link = _scaleLinks[scaleLink];
                    var scale = Scales[rig][(int)link.Channel];
                    var pivot = AimedSkin(rig, (int)link.Bone, turns).MultiplyPoint3x4(link.PivotRest);
                    skin = Matrix4x4.Translate(pivot) * Matrix4x4.Scale(Vector3.one * scale) * Matrix4x4.Translate(-pivot) * skin;
                }

                boneToWorld[i] = skin * _inverseBindPoses[bone];
            }
        }

        private Matrix4x4 AimedSkin(int rig, int bone, Matrix4x4[] turns)
        {
            var skin = SampleOnce(rig, bone);
            var link = _boneLinks[bone];
            return link >= 0 ? turns[link] * skin : skin;
        }

        private Matrix4x4 SampleOnce(int rig, int bone)
        {
            if (_sampleStamps[bone] != _sampleStamp)
            {
                _sampleStamps[bone] = _sampleStamp;
                _sampleCache[bone] = SampleUncached(rig, bone);
            }

            return _sampleCache[bone];
        }

        // Bones with CPU rows skip the textures; the rest fetch their pixels once per call
        private Matrix4x4 SampleUncached(int rig, int bone)
        {
            if (_skeleton.HasCpuRows(bone))
            {
                return _skeleton.SampleCpuBone(Rigs[rig], bone);
            }

            if (!_samplerReady)
            {
                _sampler = _skeleton.Sampler();
                _samplerReady = true;
            }

            return _sampler.SampleBone(Rigs[rig], bone);
        }

        // The CPU side of AimLinks for one rig, into a scratch array reused by every call
        private Matrix4x4[] AimTurns(int rig)
        {
            var turns = _turnScratch;
            var aim = Rigs[rig].Custom;
            var turn = Matrix4x4.identity;

            for (var k = 0; k < _links.Length; k++)
            {
                if (aim.w > 0f)
                {
                    var link = _links[k];
                    var bone = turn * SampleOnce(rig, (int)link.Bone);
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

        private static GPUScaleLink[] ResolveScaleLinks(BakedGPUAnimation skeleton, ScaleLink[] scaleLinks)
        {
            var links = new GPUScaleLink[scaleLinks?.Length ?? 0];

            for (var i = 0; i < links.Length; i++)
            {
                var bone = skeleton.FindBone(scaleLinks[i].Bone);

                if (bone < 0)
                {
                    throw new ArgumentException($"Scale link bone '{scaleLinks[i].Bone}' is not in {skeleton.name}.");
                }

                var pivot = skeleton.BindPoses[bone].inverse.GetColumn(3);
                links[i] = new GPUScaleLink
                {
                    Bone = (uint)bone,
                    Channel = (uint)scaleLinks[i].Channel,
                    PivotRest = new Vector4(pivot.x, pivot.y, pivot.z, 1f)
                };
            }

            return links;
        }

        // Each bone's nearest scale link above it (itself included), or -1. Scale links don't nest.
        private static int[] ScaleLinkPerBone(BakedGPUAnimation skeleton, GPUScaleLink[] links)
        {
            var parents = skeleton.BoneParents;
            var result = new int[skeleton.BoneCount];

            for (var bone = 0; bone < result.Length; bone++)
            {
                result[bone] = -1;

                for (var at = bone; at >= 0 && result[bone] < 0; at = parents[at])
                {
                    result[bone] = Array.FindIndex(links, l => l.Bone == at);
                }
            }

            return result;
        }

        private static int Groups(int threads) => (threads + THREAD_GROUP_SIZE - 1) / THREAD_GROUP_SIZE;

        public void Dispose()
        {
            DisposeBatch();

            if (LiveBones.IsCreated)
            {
                LiveBones.Dispose();
            }

            _rigBuffer?.Release();
            _clipBuffer?.Release();
            _boneBuffer?.Release();
            _linkBuffer?.Release();
            _boneLinkBuffer?.Release();
            _turnBuffer?.Release();
            _scaleBuffer?.Release();
            _scaleLinkBuffer?.Release();
            _boneScaleLinkBuffer?.Release();
            _scalePivotBuffer?.Release();
            _shownBuffer?.Release();
            _shownBuffer = null;
            _rigBuffer = null;
            _clipBuffer = null;
            _boneBuffer = null;
            _linkBuffer = null;
            _boneLinkBuffer = null;
            _turnBuffer = null;
            _scaleBuffer = null;
            _scaleLinkBuffer = null;
            _boneScaleLinkBuffer = null;
            _scalePivotBuffer = null;
        }
    }
}
