using System;
using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
using Object = UnityEngine.Object;
#endif

namespace BAP.VAT
{
    // Bakes a skinned mesh's clips into textures for GPU skinning: per vertex bone indices and weights, per clip bone
    // masks (from each clip's AvatarMask), and every baked frame's bone matrices. GPUSkinner draws the baked mesh from
    // them, blending up to GPUSkinnerInstance.SLOT_COUNT clips per instance. Bake from the inspector.
    [CreateAssetMenu(fileName = "BakedGPUAnimation", menuName = "BAP/VAT/Baked GPU Animation")]
    public class BakedGPUAnimation : ScriptableObject
    {
        [SerializeField] private GameObject _targetObject;
        [Tooltip("Bake a whole skeleton instead of one SkinnedMeshRenderer: every Transform under this path in the target " +
                 "(empty: the first SkinnedMeshRenderer's mesh is baked). Meshes are skinned against it by bone name " +
                 "(BoneNames, BindPoses), so several meshes can share one rig, see GPUBonePool.")]
        [SerializeField] private string _skeletonRootPath;
        [SerializeField] private AnimationConfig[] _configs;
        [SerializeField, Range(1, 120)] private int _frameRate = 30;
        [Tooltip("Pin the root bone to each clip's first frame, removing root motion. Off for in place clips, or it also " +
                 "holds the hips at standing height (bob, falls)")]
        [SerializeField] private bool _lockRootBone = true;
        [SerializeField, Range(1, 512)] private int _boneTextureSize = 128;
        [SerializeField, Range(1, 64)] private int _maskTextureSize = 16;
        [SerializeField, Range(1, 4096)] private int _transformTextureSize = 128;
        [Tooltip("Bake the blend shape curves in the clips. Off, or when no clip animates a blend shape, nothing extra is " +
                 "baked, stored or run at draw time")]
        [SerializeField] private bool _bakeBlendShapes;
        [SerializeField] private Mesh _bakedMesh;
        [SerializeField] private Texture2D _boneLookupTexture;
        [SerializeField] private Texture2D _boneWeightTexture;
        [SerializeField] private Texture2D _boneMaskTexture;
        [SerializeField] private Texture2D _transformTexture;
        [SerializeField] private int _boneCount;
        [SerializeField] private ClipMetaData[] _clipMetaData;
        [SerializeField] private Texture2D _shapeRangeTexture;
        [SerializeField] private Texture2D _shapeDeltaTexture;
        [SerializeField] private Texture2D _shapeWeightTexture;
        [SerializeField] private string[] _blendShapeNames;
        [SerializeField] private float _blendShapeReach;
        // Skeleton bakes: each bone's name and rest bind pose (world to bone at the target's rest pose), in bone order
        [SerializeField] private string[] _boneNames;
        [SerializeField] private Matrix4x4[] _bindPoses;
        // Skeleton bakes: each bone's parent bone, -1 for the skeleton root
        [SerializeField] private int[] _boneParents;

        // Bones the CPU samples often (what attachments ride, aim and scale pivots), kept as plain rows beside the
        // texture so sampling them reads neither the texture nor its masks. Filled after every bake.
        [Tooltip("Bones the CPU samples every frame (what attachments ride, aim and scale link bones). Their frames are also kept as plain rows, so sampling them skips the textures.")]
        [SerializeField] private string[] _cpuBoneNames = Array.Empty<string>();
        [SerializeField, HideInInspector] private int[] _cpuBoneSlots = Array.Empty<int>();
        [SerializeField, HideInInspector] private Vector4[] _cpuRows = Array.Empty<Vector4>();
        [SerializeField, HideInInspector] private float[] _cpuMasks = Array.Empty<float>();
        [SerializeField, HideInInspector] private int _cpuFrameCount;

        [Serializable]
        public class AnimationConfig
        {
            public AnimationClip Clip;
            public AvatarMask Mask;
            [Tooltip("Leave the blend shapes to lower slots even if this clip animates them")]
            public bool IgnoreBlendShapes;
            [Tooltip("Bake the clip mirrored left to right, as an Animator state with Mirror plays it. Left and right bones pair up by the side mark ending their name (.l/.r, _l/_r, L/R, Left/Right), and the rest pose must be symmetric")]
            public bool Mirror;
        }

        [Serializable]
        public class ClipMetaData
        {
            public int Index;
            public int StartFrame;
            public int FrameCount;
            public float LengthSeconds;
            // Looping clips are sampled without their end pose, so the shader blends their last frame into the first
            public bool Loop;
            // Animates blend shapes (and isn't set to ignore them): while playing it owns every baked shape, by its weight
            public bool DrivesBlendShapes;
        }
        public AnimationConfig[] Configs
        {
            get => _configs;
        }

        public Mesh BakedMesh
        {
            get => _bakedMesh;
        }

        public Texture2D BoneLookupTexture
        {
            get => _boneLookupTexture;
        }

        public Texture2D BoneWeightTexture
        {
            get => _boneWeightTexture;
        }

        public Texture2D BoneMaskTexture
        {
            get => _boneMaskTexture;
        }

        public Texture2D TransformTexture
        {
            get => _transformTexture;
        }

        public int BoneCount
        {
            get => _boneCount;
        }

        // Whether this asset baked a skeleton (no mesh) for GPUBonePool rather than one mesh for GPUSkinner
        public bool IsSkeleton
        {
            get => !string.IsNullOrEmpty(_skeletonRootPath);
        }

        // Skeleton bakes only: bone names in bone order, and each bone's rest bind pose
        public string[] BoneNames
        {
            get => _boneNames;
        }

        public Matrix4x4[] BindPoses
        {
            get => _bindPoses;
        }

        public int[] BoneParents
        {
            get => _boneParents;
        }

        // The bone with this name, or -1
        public int FindBone(string boneName)
        {
            return _boneNames == null ? -1 : Array.IndexOf(_boneNames, boneName);
        }

        public ClipMetaData[] MetaData
        {
            get => _clipMetaData;
        }

        // Baked blend shapes: only the ones some clip animates, in this order (the shader's compact shape index).
        // Empty when blend shapes weren't baked, and then the textures below are null.
        public int BlendShapeCount
        {
            get => _blendShapeNames?.Length ?? 0;
        }

        public string[] BlendShapeNames
        {
            get => _blendShapeNames;
        }

        public Texture2D ShapeRangeTexture
        {
            get => _shapeRangeTexture;
        }

        public Texture2D ShapeDeltaTexture
        {
            get => _shapeDeltaTexture;
        }

        public Texture2D ShapeWeightTexture
        {
            get => _shapeWeightTexture;
        }

        // How much further blend shapes can push a vertex at full weight, for draw bounds
        public float BlendShapeReach
        {
            get => _blendShapeReach;
        }

        public bool TryGetClipMetaData(AnimationClip clip, out ClipMetaData metaData)
        {
            metaData = null;

            if (TryGetClipIndex(clip, out var index))
            {
                metaData = _clipMetaData[index];
                return true;
            }

            return false;
        }

        public bool TryGetClipIndex(AnimationClip clip, out int index)
        {
            index = -1;
            for (var i = 0; i < _configs.Length; i++)
            {
                if (_configs[i].Clip == clip)
                {
                    index = i;
                    return true;
                }
            }
            return false;
        }

        // The CPU side of GPUSkinner_Blend's BlendBones for one instance: its world space skinning matrix per
        // bone (bone to world times the bind pose), for handing an instance's pose to a ragdoll. Reads the baked textures,
        // which stay readable.
        public void SampleBones(in GPUSkinnerInstance instance, Matrix4x4[] skin)
        {
            for (var bone = 0; bone < _boneCount; bone++)
            {
                skin[bone] = SampleBone(instance, bone);
            }
        }

        // One bone of SampleBones
        public Matrix4x4 SampleBone(in GPUSkinnerInstance instance, int bone) =>
            HasCpuRows(bone) ? SampleCpuBone(instance, bone) : Sampler().SampleBone(instance, bone);

        // Whether the bone's frames are kept as plain rows (_cpuBoneNames)
        public bool HasCpuRows(int bone) => bone < _cpuBoneSlots.Length && _cpuBoneSlots[bone] >= 0;

        // The plain rows as SampleCpuBone reads them, for GPUBonePool's Burst batch
        internal Vector4[] CpuRows => _cpuRows;
        internal float[] CpuMasks => _cpuMasks;
        internal int CpuFrameCount => _cpuFrameCount;
        internal int CpuBoneCount => _cpuBoneNames.Length;
        internal int CpuBoneSlot(int bone) => _cpuBoneSlots[bone];

        // SampleBone from the plain rows, for a bone with HasCpuRows
        public Matrix4x4 SampleCpuBone(in GPUSkinnerInstance instance, int bone)
        {
            var slotOfBone = _cpuBoneSlots[bone];
            var rows = slotOfBone * _cpuFrameCount * 3;
            Vector4 row0 = default, row1 = default, row2 = default;
            var remaining = 1f;

            for (var slot = GPUSkinnerInstance.SLOT_COUNT - 1; slot >= 0; slot--)
            {
                instance.GetSlot(slot, out var clip, out var time, out var weight);

                if (weight <= 0.001f)
                {
                    continue;
                }

                var influence = weight * _cpuMasks[clip * _cpuBoneNames.Length + slotOfBone];
                var w = influence * remaining;

                if (w > 0.001f)
                {
                    GetFramePair(_clipMetaData[clip], time, out var frameA, out var frameB, out var t);
                    AddCpuRows(rows + frameA * 3, w * (1f - t), ref row0, ref row1, ref row2);
                    AddCpuRows(rows + frameB * 3, w * t, ref row0, ref row1, ref row2);
                }

                remaining *= 1f - influence;
            }

            var blended = Matrix4x4.identity;
            blended.SetRow(0, row0);
            blended.SetRow(1, row1);
            blended.SetRow(2, row2);
            return instance.ObjectToWorld * blended;
        }

        private void AddCpuRows(int at, float weight, ref Vector4 row0, ref Vector4 row1, ref Vector4 row2)
        {
            row0 += _cpuRows[at] * weight;
            row1 += _cpuRows[at + 1] * weight;
            row2 += _cpuRows[at + 2] * weight;
        }

        // Samples bones from the baked textures' pixels, fetched once. Use one for a batch of samples and drop it:
        // the pixels it holds are only good until the textures change or play mode does.
        public BoneSampler Sampler() => new BoneSampler(this);

        public readonly struct BoneSampler
        {
            private readonly BakedGPUAnimation _bake;
            private readonly NativeArray<Color> _transforms;
            private readonly NativeArray<Color> _masks;
            private readonly int _width;

            public BoneSampler(BakedGPUAnimation bake)
            {
                _bake = bake;
                _transforms = bake._transformTexture.GetPixelData<Color>(0);
                _masks = bake._boneMaskTexture.GetPixelData<Color>(0);
                _width = bake._transformTexture.width;
            }

            public Matrix4x4 SampleBone(in GPUSkinnerInstance instance, int bone) =>
                _bake.SampleBone(_transforms, _masks, _width, instance, bone);
        }

        private Matrix4x4 SampleBone(NativeArray<Color> transforms, NativeArray<Color> masks, int width, in GPUSkinnerInstance instance, int bone)
        {
            Vector4 row0 = default, row1 = default, row2 = default;
            var remaining = 1f;

            // Slots blend in reverse order (7 → 0): higher slots override lower ones by their mask and weight
            for (var slot = GPUSkinnerInstance.SLOT_COUNT - 1; slot >= 0; slot--)
            {
                instance.GetSlot(slot, out var clip, out var time, out var weight);

                if (weight <= 0.001f)
                {
                    continue;
                }

                // One texel per (clip, bone), row major
                var influence = weight * masks[clip * _boneCount + bone].r;
                var w = influence * remaining;

                if (w > 0.001f)
                {
                    AddClipMatrix(transforms, width, bone, clip, time, w, ref row0, ref row1, ref row2);
                }

                remaining *= 1f - influence;
            }

            var blended = Matrix4x4.identity;
            blended.SetRow(0, row0);
            blended.SetRow(1, row1);
            blended.SetRow(2, row2);
            return instance.ObjectToWorld * blended;
        }

        // The CPU side of GPUSkinner_Blend's BlendShapes for one instance: its weight per baked blend shape, in
        // BlendShapeNames order. Leaves weights untouched when no blend shapes were baked.
        public void SampleBlendShapes(in GPUSkinnerInstance instance, float[] weights)
        {
            var shapeCount = BlendShapeCount;

            if (shapeCount == 0)
            {
                return;
            }

            var data = _shapeWeightTexture.GetPixelData<Color>(0);

            for (var shape = 0; shape < shapeCount; shape++)
            {
                var blended = 0f;
                var remaining = 1f;

                for (var slot = GPUSkinnerInstance.SLOT_COUNT - 1; slot >= 0; slot--)
                {
                    instance.GetSlot(slot, out var clip, out var time, out var weight);

                    if (weight <= 0.001f)
                    {
                        continue;
                    }

                    var influence = _clipMetaData[clip].DrivesBlendShapes ? weight : 0f;
                    var w = influence * remaining;

                    if (w > 0.001f)
                    {
                        GetFramePair(_clipMetaData[clip], time, out var frameA, out var frameB, out var t);
                        blended += Mathf.Lerp(GetFrameShapeWeight(data, shape, frameA), GetFrameShapeWeight(data, shape, frameB), t) * w;
                    }

                    remaining *= 1f - influence;
                }

                weights[shape] = blended;
            }
        }

        // Four (frame, shape) weights per texel, like the shader's GetFrameShapeWeight
        private float GetFrameShapeWeight(NativeArray<Color> data, int shape, int globalFrame)
        {
            var index = globalFrame * BlendShapeCount + shape;
            return data[index >> 2][index & 3];
        }

        // The two global frames either side of the time and how far between them, like the shader's GetFramePair
        private static void GetFramePair(ClipMetaData data, float time, out int frameA, out int frameB, out float t)
        {
            var frameCount = (float) data.FrameCount;
            var position = time * (data.Loop ? frameCount : frameCount - 1f);
            var frame = Mathf.Min(Mathf.Floor(position), frameCount - 1f);
            var next = frame + 1f;
            next = data.Loop ? next >= frameCount ? 0f : next : Mathf.Min(next, frameCount - 1f);
            t = Mathf.Clamp01(position - frame);
            frameA = data.StartFrame + (int) frame;
            frameB = data.StartFrame + (int) next;
        }

        // Adds the clip's bone matrix at the time, lerped between the baked frames either side like the shader's
        // GetBoneMatrix, at the weight
        private void AddClipMatrix(
            NativeArray<Color> transforms,
            int width,
            int bone,
            int clip,
            float time,
            float weight,
            ref Vector4 row0,
            ref Vector4 row1,
            ref Vector4 row2)
        {
            GetFramePair(_clipMetaData[clip], time, out var frameA, out var frameB, out var t);
            AddFrameRows(transforms, width, frameA * _boneCount + bone, weight * (1f - t), ref row0, ref row1, ref row2);
            AddFrameRows(transforms, width, frameB * _boneCount + bone, weight * t, ref row0, ref row1, ref row2);
        }

        // Three rows of texels per baked matrix: its affine part (the bottom row is always 0 0 0 1)
        private static void AddFrameRows(
            NativeArray<Color> transforms,
            int size,
            int matrixIndex,
            float weight,
            ref Vector4 row0,
            ref Vector4 row1,
            ref Vector4 row2)
        {
            var pixel = matrixIndex / size * 3 * size + matrixIndex % size;
            row0 += (Vector4) transforms[pixel] * weight;
            row1 += (Vector4) transforms[pixel + size] * weight;
            row2 += (Vector4) transforms[pixel + size * 2] * weight;
        }

#if UNITY_EDITOR

        // Copies the _cpuBoneNames bones' frames and masks out of the baked textures. Runs after every skeleton bake;
        // run it alone after changing the list.
        [ContextMenu("Rebuild CPU Bone Rows")]
        public void BuildCpuRows()
        {
            _cpuBoneSlots = new int[_boneCount];
            Array.Fill(_cpuBoneSlots, -1);
            var bones = new int[_cpuBoneNames.Length];

            for (var k = 0; k < bones.Length; k++)
            {
                bones[k] = FindBone(_cpuBoneNames[k]);

                if (bones[k] < 0)
                {
                    throw new ArgumentException($"CPU bone '{_cpuBoneNames[k]}' is not in {name}.");
                }

                _cpuBoneSlots[bones[k]] = k;
            }

            _cpuFrameCount = 0;
            foreach (var clip in _clipMetaData)
            {
                _cpuFrameCount = Mathf.Max(_cpuFrameCount, clip.StartFrame + clip.FrameCount);
            }

            var transforms = _transformTexture.GetPixelData<Color>(0);
            var masks = _boneMaskTexture.GetPixelData<Color>(0);
            var size = _transformTexture.width;
            _cpuRows = new Vector4[bones.Length * _cpuFrameCount * 3];
            _cpuMasks = new float[_clipMetaData.Length * bones.Length];

            for (var k = 0; k < bones.Length; k++)
            {
                for (var frame = 0; frame < _cpuFrameCount; frame++)
                {
                    Vector4 row0 = default, row1 = default, row2 = default;
                    AddFrameRows(transforms, size, frame * _boneCount + bones[k], 1f, ref row0, ref row1, ref row2);
                    var at = (k * _cpuFrameCount + frame) * 3;
                    _cpuRows[at] = row0;
                    _cpuRows[at + 1] = row1;
                    _cpuRows[at + 2] = row2;
                }

                for (var clip = 0; clip < _clipMetaData.Length; clip++)
                {
                    _cpuMasks[clip * bones.Length + k] = masks[clip * _boneCount + bones[k]].r;
                }
            }

            EditorUtility.SetDirty(this);
        }

        // Run from BakedGPUAnimationEditor's Bake button
        public void BakeAnimation()
        {
            if (_targetObject == null)
            {
                Debug.LogError("Target GameObject must be assigned.");
                return;
            }

            var instance = Instantiate(_targetObject);

            try
            {
                if (IsSkeleton)
                {
                    BakeSkeleton(instance);
                }
                else
                {
                    BakeMesh(instance);
                }
            }
            finally
            {
                DestroyImmediate(instance);
            }
        }

        // A whole skeleton, no mesh: every Transform under the skeleton root is a bone, with its rest pose as bind pose
        private void BakeSkeleton(GameObject instance)
        {
            var root = instance.transform.Find(_skeletonRootPath);

            if (root == null)
            {
                Debug.LogError($"Skeleton root '{_skeletonRootPath}' not found under {_targetObject.name}.");
                return;
            }

            // Meshes skinned against the skeleton are in the target's space, so it stands at the origin
            instance.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            var bones = root.GetComponentsInChildren<Transform>(true);
            var bindPoses = new Matrix4x4[bones.Length];
            var boneNames = new string[bones.Length];
            var boneParents = new int[bones.Length];

            // The bind pose is the rest pose: take it from the skinned mesh that binds the most of these bones (the
            // target may stand posed), and from the transforms only for bones no mesh binds
            var reference = MostBoundMesh(instance, bones);
            var referenceBones = reference != null ? reference.bones : Array.Empty<Transform>();

            for (var i = 0; i < bones.Length; i++)
            {
                var bound = Array.IndexOf(referenceBones, bones[i]);
                bindPoses[i] = bound >= 0 ? reference.sharedMesh.bindposes[bound] : bones[i].worldToLocalMatrix;
                boneNames[i] = bones[i].name;
                boneParents[i] = i == 0 ? -1 : Array.IndexOf(bones, bones[i].parent);
            }

            if (!BakeClips(instance, bones, bindPoses, root, out var maskTexture, out var transformTexture, out _))
            {
                return;
            }

            _boneNames = boneNames;
            _bindPoses = bindPoses;
            _boneParents = boneParents;
            _blendShapeNames = Array.Empty<string>();
            _blendShapeReach = 0f;

            DeleteAllSubAssets();

            SaveAsSubAsset(ref _boneMaskTexture, maskTexture, "BoneMaskTexture");
            SaveAsSubAsset(ref _transformTexture, transformTexture, "TransformTexture");
            _bakedMesh = null;
            _boneLookupTexture = null;
            _boneWeightTexture = null;
            _shapeRangeTexture = null;
            _shapeDeltaTexture = null;
            _shapeWeightTexture = null;

            BuildCpuRows();
            EditorUtility.SetDirty(this);
            AssetDatabase.SaveAssets();
            Debug.Log($"Baked skeleton: {bones.Length} bones, {_clipMetaData.Length} clips.");
        }

        private static SkinnedMeshRenderer MostBoundMesh(GameObject instance, Transform[] bones)
        {
            SkinnedMeshRenderer best = null;
            var bestCount = 0;

            foreach (var renderer in instance.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var count = 0;

                foreach (var bone in renderer.bones)
                {
                    if (Array.IndexOf(bones, bone) >= 0)
                    {
                        count++;
                    }
                }

                if (count > bestCount)
                {
                    best = renderer;
                    bestCount = count;
                }
            }

            return best;
        }

        private void BakeMesh(GameObject instance)
        {
            var skinnedMeshRenderer = instance.GetComponentInChildren<SkinnedMeshRenderer>();

            if (skinnedMeshRenderer == null)
            {
                Debug.LogError("Skinned Mesh Renderer not found in the target GameObject.");
                return;
            }

            var bakedMesh = Instantiate(skinnedMeshRenderer.sharedMesh);
            var vertexCount = bakedMesh.vertexCount;
            var boneWeights = bakedMesh.boneWeights;
            var maxVertexCount = _boneTextureSize * _boneTextureSize;

            if (vertexCount > maxVertexCount)
            {
                Debug.LogError($"Bone texture overflow - {vertexCount}/{maxVertexCount}");
                return;
            }

            var boneLookupTexture = NewDataTexture(_boneTextureSize);
            var boneWeightTexture = NewDataTexture(_boneTextureSize);

            for (var i = 0; i < vertexCount; i++)
            {
                var x = i % _boneTextureSize;
                var y = i / _boneTextureSize;
                var weight = boneWeights[i];
                boneLookupTexture.SetPixel(x, y, new Color(weight.boneIndex0, weight.boneIndex1, weight.boneIndex2, weight.boneIndex3));
                boneWeightTexture.SetPixel(x, y, new Color(weight.weight0, weight.weight1, weight.weight2, weight.weight3));
            }

            boneLookupTexture.Apply();
            boneWeightTexture.Apply();

            if (!BakeClips(instance, skinnedMeshRenderer.bones, bakedMesh.bindposes, skinnedMeshRenderer.rootBone,
                    out var maskTexture, out var transformTexture, out var totalFrameCount))
            {
                return;
            }

            if (!BakeBlendShapes(instance.transform, skinnedMeshRenderer, bakedMesh, totalFrameCount,
                    out var shapeRangeTexture, out var shapeDeltaTexture, out var shapeWeightTexture))
            {
                return;
            }

            // The shaders read the baked deltas instead, so the mesh's own copy would only cost memory
            bakedMesh.ClearBlendShapes();
            _boneNames = null;
            _bindPoses = null;
            _boneParents = null;

            DeleteAllSubAssets();

            SaveAsSubAsset(ref _boneLookupTexture, boneLookupTexture, "BoneLookupTexture");
            SaveAsSubAsset(ref _boneWeightTexture, boneWeightTexture, "BoneWeightTexture");
            SaveAsSubAsset(ref _boneMaskTexture, maskTexture, "BoneMaskTexture");
            SaveAsSubAsset(ref _transformTexture, transformTexture, "TransformTexture");
            SaveAsSubAsset(ref _bakedMesh, bakedMesh, "BakedMesh");

            _shapeRangeTexture = null;
            _shapeDeltaTexture = null;
            _shapeWeightTexture = null;

            if (BlendShapeCount > 0)
            {
                SaveAsSubAsset(ref _shapeRangeTexture, shapeRangeTexture, "ShapeRangeTexture");
                SaveAsSubAsset(ref _shapeDeltaTexture, shapeDeltaTexture, "ShapeDeltaTexture");
                SaveAsSubAsset(ref _shapeWeightTexture, shapeWeightTexture, "ShapeWeightTexture");
            }

            EditorUtility.SetDirty(this);
            AssetDatabase.SaveAssets();
            Debug.Log("Baking complete! Assets saved.");
        }

        // The per clip bone masks and every baked frame's bone matrices (bone to world times its bind pose), for any
        // list of bones. Fills BoneCount and the clip meta data.
        private bool BakeClips(
            GameObject instance,
            Transform[] bones,
            Matrix4x4[] bindPoses,
            Transform rootBone,
            out Texture2D maskTexture,
            out Texture2D transformTexture,
            out int totalFrameCount)
        {
            maskTexture = null;
            transformTexture = null;
            totalFrameCount = 0;
            _boneCount = bones.Length;

            var totalMaskRowsNeeded = _configs.Length * _boneCount;
            var totalMaskRowsAvailable = _maskTextureSize * _maskTextureSize;

            if (totalMaskRowsNeeded > totalMaskRowsAvailable)
            {
                Debug.LogError($"Mask texture overflow - {totalMaskRowsAvailable}/{totalMaskRowsNeeded}");
                return false;
            }

            maskTexture = NewDataTexture(_maskTextureSize);
            var maskIndex = 0;

            for (var i = 0; i < _configs.Length; i++)
            {
                var mask = _configs[i].Mask;
                var maskLookup = new Dictionary<string, bool>();

                if (mask != null)
                {
                    for (var j = 0; j < mask.transformCount; j++)
                        maskLookup[mask.GetTransformPath(j)] = mask.GetTransformActive(j);
                }

                for (var j = 0; j < _boneCount; j++)
                {
                    var path = GetTransformPathRelativeTo(instance.transform, bones[j]);
                    var active = !maskLookup.TryGetValue(path, out var masked) || masked;
                    maskTexture.SetPixel(maskIndex % _maskTextureSize, maskIndex / _maskTextureSize, new Color(active ? 1f : 0f, 0, 0, 0));
                    maskIndex++;
                }
            }

            maskTexture.Apply();

            var clipsLength = _configs.Length;

            // Checked before anything is sampled, so an overflowing bake leaves the asset as it was
            var framesNeeded = 0;
            foreach (var config in _configs)
            {
                framesNeeded += Mathf.CeilToInt(config.Clip.length * _frameRate);
            }

            // Matrices fill the texture in bands three rows tall, one matrix per column
            var matricesNeeded = framesNeeded * _boneCount;
            var matricesAvailable = _transformTextureSize / 3 * _transformTextureSize;

            if (matricesNeeded > matricesAvailable)
            {
                throw new InvalidOperationException($"Transform texture overflow - {matricesAvailable}/{matricesNeeded} matrices; raise the transform texture size.");
            }

            var clipData = new Matrix4x4[clipsLength][,];
            _clipMetaData = new ClipMetaData[clipsLength];

            for (var i = 0; i < clipsLength; i++)
            {
                var animationClip = _configs[i].Clip;
                var clipLength = animationClip.length;
                var frameCount = Mathf.CeilToInt(animationClip.length * _frameRate);

                _clipMetaData[i] = new ClipMetaData
                {
                    Index = i,
                    StartFrame = totalFrameCount,
                    FrameCount = frameCount,
                    LengthSeconds = frameCount / (float)_frameRate,
                    Loop = animationClip.isLooping
                };

                totalFrameCount += frameCount;

                clipData[i] = new Matrix4x4[frameCount, _boneCount];
                // A loop's end pose is its first frame, so sampling up to the end would hold that pose twice per loop
                var dt = animationClip.isLooping ? clipLength / frameCount : clipLength / (frameCount - 1);

                using var sampler = new ClipSampler(instance, animationClip);
                sampler.Sample(0f);
                var rootBonePosition = rootBone.position;

                for (var j = 0; j < frameCount; j++)
                {
                    sampler.Sample(j * dt);

                    if (_lockRootBone)
                    {
                        rootBone.position = rootBonePosition;
                    }

                    for (var k = 0; k < _boneCount; k++)
                    {
                        clipData[i][j, k] = bones[k].localToWorldMatrix * bindPoses[k];
                    }
                }

                if (_configs[i].Mirror)
                {
                    MirrorFrames(clipData[i], MirrorPartners(bones));
                }
            }

            transformTexture = NewDataTexture(_transformTextureSize);
            var matrixIndex = 0;

            for (var i = 0; i < clipsLength; i++)
            {
                for (var j = 0; j < _clipMetaData[i].FrameCount; j++)
                {
                    for (var k = 0; k < _boneCount; k++)
                    {
                        var m = clipData[i][j, k];
                        var x = matrixIndex % _transformTextureSize;
                        var y = matrixIndex / _transformTextureSize * 3;

                        transformTexture.SetPixel(x, y, new Color(m.m00, m.m01, m.m02, m.m03));
                        transformTexture.SetPixel(x, y + 1, new Color(m.m10, m.m11, m.m12, m.m13));
                        transformTexture.SetPixel(x, y + 2, new Color(m.m20, m.m21, m.m22, m.m23));
                        matrixIndex++;
                    }
                }
            }

            transformTexture.Apply();
            return true;
        }

        // Poses the target at a clip's time. Generic clips sample straight onto the transforms; humanoid clips need the
        // target's Animator and avatar to retarget, and in the editor only AnimationMode sampling applies them.
        // A mirrored pose, frame by frame: each bone takes its partner's skin matrix reflected through the skeleton's YZ
        // plane (R * skin * R, R flipping X). With a symmetric rest pose that is the pose mirrored left to right.
        private static void MirrorFrames(Matrix4x4[,] frames, int[] partners)
        {
            var reflect = Matrix4x4.Scale(new Vector3(-1f, 1f, 1f));
            var frame = new Matrix4x4[partners.Length];

            for (var j = 0; j < frames.GetLength(0); j++)
            {
                for (var k = 0; k < partners.Length; k++)
                {
                    frame[k] = frames[j, k];
                }

                for (var k = 0; k < partners.Length; k++)
                {
                    frames[j, k] = reflect * frame[partners[k]] * reflect;
                }
            }
        }

        // Each bone's mirror partner by name, or the bone itself for bones on the centre line
        private static int[] MirrorPartners(Transform[] bones)
        {
            var byName = new Dictionary<string, int>();

            for (var k = 0; k < bones.Length; k++)
            {
                byName[bones[k].name] = k;
            }

            var partners = new int[bones.Length];

            for (var k = 0; k < bones.Length; k++)
            {
                partners[k] = byName.TryGetValue(MirroredName(bones[k].name), out var partner) ? partner : k;
            }

            return partners;
        }

        // Side marks at the end of a bone name
        private static readonly (string, string)[] SIDE_MARKS =
        {
            (".l", ".r"), ("_l", "_r"), (" l", " r"), (".L", ".R"), ("_L", "_R"), (" L", " R"), ("Left", "Right")
        };

        private static string MirroredName(string name)
        {
            foreach (var (left, right) in SIDE_MARKS)
            {
                if (name.EndsWith(left, StringComparison.Ordinal))
                {
                    return name.Substring(0, name.Length - left.Length) + right;
                }

                if (name.EndsWith(right, StringComparison.Ordinal))
                {
                    return name.Substring(0, name.Length - right.Length) + left;
                }
            }

            return name;
        }

        private sealed class ClipSampler : IDisposable
        {
            private readonly GameObject _instance;
            private readonly AnimationClip _clip;
            private readonly GameObject _animatorObject;
            private readonly bool _startedAnimationMode;
            private readonly Transform _hips;
            private readonly float _levelOffset;

            public ClipSampler(GameObject instance, AnimationClip clip)
            {
                _instance = instance;
                _clip = clip;

                if (!clip.isHumanMotion)
                {
                    return;
                }

                var animator = instance.GetComponentInChildren<Animator>();

                if (animator == null || animator.avatar == null || !animator.avatar.isHuman)
                {
                    throw new InvalidOperationException($"{clip.name} is a humanoid clip; the target needs an Animator with a humanoid avatar.");
                }

                _animatorObject = animator.gameObject;

                // The clip's Root Transform Position (Y) Offset, which an Animator applies to the body and sampling
                // through AnimationMode leaves out; it is in the avatar's normalised units
                _hips = animator.GetBoneTransform(HumanBodyBones.Hips);
                _levelOffset = AnimationUtility.GetAnimationClipSettings(clip).level * animator.humanScale;

                if (!AnimationMode.InAnimationMode())
                {
                    AnimationMode.StartAnimationMode();
                    _startedAnimationMode = true;
                }
            }

            public void Sample(float time)
            {
                if (_animatorObject == null)
                {
                    var oldWrapMode = _clip.wrapMode;
                    _clip.wrapMode = WrapMode.Clamp;
                    _clip.SampleAnimation(_instance, time);
                    _clip.wrapMode = oldWrapMode;
                    return;
                }

                AnimationMode.BeginSampling();
                AnimationMode.SampleAnimationClip(_animatorObject, _clip, time);
                AnimationMode.EndSampling();

                if (_levelOffset != 0f)
                {
                    _hips.position -= _animatorObject.transform.up * _levelOffset;
                }
            }

            public void Dispose()
            {
                if (_startedAnimationMode)
                {
                    AnimationMode.StopAnimationMode();
                }

            }
        }

        // Linear (no sRGB conversion), unfiltered float data: every texel is read back exactly as baked
        private static Texture2D NewDataTexture(int size)
        {
            return new Texture2D(size, size, TextureFormat.RGBAFloat, false, true)
            {
                filterMode = FilterMode.Point,
                wrapMode = TextureWrapMode.Clamp
            };
        }

        // Bakes the blend shapes the clips animate: their weights per baked frame, and their deltas as a sparse list per
        // vertex. Sets each clip's DrivesBlendShapes and the blend shape outputs. Bakes nothing, and returns true, when
        // blend shapes are off or no clip animates one. False on failure, already logged.
        private bool BakeBlendShapes(
            Transform root,
            SkinnedMeshRenderer skinnedMeshRenderer,
            Mesh mesh,
            int totalFrameCount,
            out Texture2D rangeTexture,
            out Texture2D deltaTexture,
            out Texture2D weightTexture)
        {
            rangeTexture = deltaTexture = weightTexture = null;
            _blendShapeNames = Array.Empty<string>();
            _blendShapeReach = 0f;

            const string PREFIX = "blendShape.";
            var rendererPath = GetTransformPathRelativeTo(root, skinnedMeshRenderer.transform);

            // Each clip's curves by mesh blend shape index, null for clips that don't drive blend shapes
            var clipCurves = new Dictionary<int, AnimationCurve>[_configs.Length];
            var animated = new SortedSet<int>();

            for (var i = 0; i < _configs.Length; i++)
            {
                _clipMetaData[i].DrivesBlendShapes = false;

                if (!_bakeBlendShapes || _configs[i].IgnoreBlendShapes || mesh.blendShapeCount == 0)
                {
                    continue;
                }

                var curves = new Dictionary<int, AnimationCurve>();

                foreach (var binding in AnimationUtility.GetCurveBindings(_configs[i].Clip))
                {
                    if (binding.type != typeof(SkinnedMeshRenderer) || binding.path != rendererPath ||
                        !binding.propertyName.StartsWith(PREFIX, StringComparison.Ordinal))
                    {
                        continue;
                    }

                    var shapeName = binding.propertyName.Substring(PREFIX.Length);
                    var shapeIndex = mesh.GetBlendShapeIndex(shapeName);

                    if (shapeIndex < 0)
                    {
                        Debug.LogWarning($"{_configs[i].Clip.name} animates blend shape '{shapeName}', which the mesh doesn't have.");
                        continue;
                    }

                    curves[shapeIndex] = AnimationUtility.GetEditorCurve(_configs[i].Clip, binding);
                    animated.Add(shapeIndex);
                }

                if (curves.Count > 0)
                {
                    clipCurves[i] = curves;
                    _clipMetaData[i].DrivesBlendShapes = true;
                }
            }

            if (animated.Count == 0)
            {
                return true;
            }

            var shapes = new List<int>(animated);
            var shapeCount = shapes.Count;
            var vertexCount = mesh.vertexCount;

            // Blend shape curves are 0-100 by convention, scaled so that 1 means the shape's last (full) frame. Only that
            // frame is baked: in between frames would make each shape piecewise.
            var frameWeights = new float[shapeCount];
            var names = new string[shapeCount];

            for (var c = 0; c < shapeCount; c++)
            {
                var frames = mesh.GetBlendShapeFrameCount(shapes[c]);
                names[c] = mesh.GetBlendShapeName(shapes[c]);
                frameWeights[c] = mesh.GetBlendShapeFrameWeight(shapes[c], frames - 1);

                if (frames > 1)
                {
                    Debug.LogWarning($"Blend shape '{names[c]}' has {frames} frames, only its last is baked.");
                }
            }

            // Weights: four (global frame, shape) pairs per texel
            var weightCount = totalFrameCount * shapeCount;
            var weightSize = SquareSize((weightCount + 3) / 4);

            if (weightSize > SystemInfo.maxTextureSize)
            {
                Debug.LogError($"Blend shape weight texture overflow - needs {weightSize}, max {SystemInfo.maxTextureSize}");
                return false;
            }

            var weights = new Color[weightSize * weightSize];

            for (var i = 0; i < _configs.Length; i++)
            {
                var curves = clipCurves[i];

                if (curves == null)
                {
                    continue; // Never read: the blend pass masks this clip out of the blend shapes
                }

                var meta = _clipMetaData[i];
                var clipLength = _configs[i].Clip.length;
                // The same sample times as the bone frames
                var dt = meta.Loop ? clipLength / meta.FrameCount : clipLength / (meta.FrameCount - 1);

                for (var j = 0; j < meta.FrameCount; j++)
                {
                    // A one frame clip has an infinite dt
                    var time = j == 0 ? 0f : j * dt;

                    for (var c = 0; c < shapeCount; c++)
                    {
                        // Shapes this clip doesn't animate rest at 0
                        var value = curves.TryGetValue(shapes[c], out var curve) ? curve.Evaluate(time) / frameWeights[c] : 0f;
                        var index = (meta.StartFrame + j) * shapeCount + c;
                        var texel = weights[index >> 2];
                        texel[index & 3] = value;
                        weights[index >> 2] = texel;
                    }
                }
            }

            // Deltas: per vertex, the shapes that move it
            var entries = new List<(int Shape, Vector3 Position, Vector3 Normal, Vector3 Tangent)>[vertexCount];
            var deltaPositions = new Vector3[vertexCount];
            var deltaNormals = new Vector3[vertexCount];
            var deltaTangents = new Vector3[vertexCount];

            for (var c = 0; c < shapeCount; c++)
            {
                mesh.GetBlendShapeFrameVertices(shapes[c], mesh.GetBlendShapeFrameCount(shapes[c]) - 1, deltaPositions,
                    deltaNormals, deltaTangents);

                for (var v = 0; v < vertexCount; v++)
                {
                    const float EPSILON = 1e-12f;

                    if (deltaPositions[v].sqrMagnitude < EPSILON && deltaNormals[v].sqrMagnitude < EPSILON &&
                        deltaTangents[v].sqrMagnitude < EPSILON)
                    {
                        continue;
                    }

                    (entries[v] ??= new List<(int Shape, Vector3 Position, Vector3 Normal, Vector3 Tangent)>()).Add((c, deltaPositions[v],
                        deltaNormals[v], deltaTangents[v]));
                }
            }

            var entryCount = 0;

            for (var v = 0; v < vertexCount; v++)
            {
                entryCount += entries[v]?.Count ?? 0;
            }

            var deltaSize = SquareSize(Mathf.Max(entryCount * 3, 1));

            if (deltaSize > SystemInfo.maxTextureSize)
            {
                Debug.LogError($"Blend shape delta texture overflow - needs {deltaSize}, max {SystemInfo.maxTextureSize}");
                return false;
            }

            // Ranges share the bone textures' layout (one texel per vertex), the vertex count already fits
            var ranges = new Color[_boneTextureSize * _boneTextureSize];
            var deltas = new Color[deltaSize * deltaSize];
            var entry = 0;

            for (var v = 0; v < vertexCount; v++)
            {
                var list = entries[v];
                var count = list?.Count ?? 0;
                ranges[v] = new Color(entry, count, 0f, 0f);

                if (list == null)
                {
                    continue;
                }

                var reach = 0f;

                foreach (var (shape, position, normal, tangent) in list)
                {
                    deltas[entry * 3] = new Color(position.x, position.y, position.z, shape);
                    deltas[entry * 3 + 1] = new Color(normal.x, normal.y, normal.z, 0f);
                    deltas[entry * 3 + 2] = new Color(tangent.x, tangent.y, tangent.z, 0f);
                    reach += position.magnitude;
                    entry++;
                }

                _blendShapeReach = Mathf.Max(_blendShapeReach, reach);
            }

            rangeTexture = CreateDataTexture(_boneTextureSize, ranges);
            deltaTexture = CreateDataTexture(deltaSize, deltas);
            weightTexture = CreateDataTexture(weightSize, weights);
            _blendShapeNames = names;

            Debug.Log($"Baked {shapeCount} blend shapes: {entryCount} vertex deltas, {totalFrameCount} frames of weights.");
            return true;
        }

        // Smallest square texture side holding the texel count
        private static int SquareSize(int texels)
        {
            var size = Mathf.Max(1, Mathf.CeilToInt(Mathf.Sqrt(texels)));

            while (size * size < texels)
            {
                size++;
            }

            return size;
        }

        private static Texture2D CreateDataTexture(int size, Color[] pixels)
        {
            var texture = NewDataTexture(size);
            texture.SetPixels(pixels);
            texture.Apply();
            return texture;
        }

        private void SaveAsSubAsset<T>(ref T field, T newAsset, string assetName) where T : Object
        {
            if (field != null)
                DestroyImmediate(field, true); // Remove old asset before replacing

            field = newAsset;
            field.name = assetName;
            AssetDatabase.AddObjectToAsset(field, this); // Attach as sub-asset
            EditorUtility.SetDirty(this);
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
        }

        private void DeleteAllSubAssets()
        {
            var assetPath = AssetDatabase.GetAssetPath(this);
            if (string.IsNullOrEmpty(assetPath))
            {
                Debug.LogWarning("Cannot delete sub-assets: ScriptableObject is not an asset.");
                return;
            }

            var assets = AssetDatabase.LoadAllAssetsAtPath(assetPath);
            foreach (var asset in assets)
            {
                if (asset != this)
                {
                    DestroyImmediate(asset, true); // Remove from disk
                }
            }

            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Debug.Log("Deleted all sub-assets from: " + assetPath);
        }

        private string GetTransformPathRelativeTo(Transform root, Transform target)
        {
            if (target == root)
                return "";

            var path = target.name;
            var current = target.parent;

            while (current != null && current != root)
            {
                path = current.name + "/" + path;
                current = current.parent;
            }

            return path;
        }
#endif
    }
}
