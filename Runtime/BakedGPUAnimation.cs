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
        [SerializeField] private AnimationConfig[] _configs;
        [SerializeField, Range(1, 120)] private int _frameRate = 30;
        [Tooltip("Pin the root bone to each clip's first frame, removing root motion. Off for in place clips, or it also " +
                 "holds the hips at standing height (bob, falls)")]
        [SerializeField] private bool _lockRootBone = true;
        [SerializeField, Range(1, 512)] private int _boneTextureSize = 128;
        [SerializeField, Range(1, 32)] private int _maskTextureSize = 16;
        [SerializeField, Range(1, 4096)] private int _transformTextureSize = 128;
        [SerializeField] private Mesh _bakedMesh;
        [SerializeField] private Texture2D _boneLookupTexture;
        [SerializeField] private Texture2D _boneWeightTexture;
        [SerializeField] private Texture2D _boneMaskTexture;
        [SerializeField] private Texture2D _transformTexture;
        [SerializeField] private int _boneCount;
        [SerializeField] private ClipMetaData[] _clipMetaData;

        [Serializable]
        public class AnimationConfig
        {
            public AnimationClip Clip;
            public AvatarMask Mask;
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

        public ClipMetaData[] MetaData
        {
            get => _clipMetaData;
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
            var transforms = _transformTexture.GetPixelData<Color>(0);
            var masks = _boneMaskTexture.GetPixelData<Color>(0);

            for (var bone = 0; bone < _boneCount; bone++)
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
                        AddClipMatrix(transforms, bone, clip, time, w, ref row0, ref row1, ref row2);
                    }

                    remaining *= 1f - influence;
                }

                var blended = Matrix4x4.identity;
                blended.SetRow(0, row0);
                blended.SetRow(1, row1);
                blended.SetRow(2, row2);
                skin[bone] = instance.ObjectToWorld * blended;
            }
        }

        // Adds the clip's bone matrix at the time, lerped between the baked frames either side like the shader's
        // GetBoneMatrix, at the weight
        private void AddClipMatrix(
            NativeArray<Color> transforms,
            int bone,
            int clip,
            float time,
            float weight,
            ref Vector4 row0,
            ref Vector4 row1,
            ref Vector4 row2)
        {
            var data = _clipMetaData[clip];
            var frameCount = (float) data.FrameCount;
            var position = time * (data.Loop ? frameCount : frameCount - 1f);
            var frame = Mathf.Min(Mathf.Floor(position), frameCount - 1f);
            var next = frame + 1f;
            next = data.Loop ? next >= frameCount ? 0f : next : Mathf.Min(next, frameCount - 1f);
            var t = Mathf.Clamp01(position - frame);

            AddFrameRows(transforms, (data.StartFrame + (int) frame) * _boneCount + bone, weight * (1f - t), ref row0, ref row1, ref row2);
            AddFrameRows(transforms, (data.StartFrame + (int) next) * _boneCount + bone, weight * t, ref row0, ref row1, ref row2);
        }

        // Four rows of texels per baked matrix, the top three hold the affine part
        private void AddFrameRows(
            NativeArray<Color> transforms,
            int matrixIndex,
            float weight,
            ref Vector4 row0,
            ref Vector4 row1,
            ref Vector4 row2)
        {
            var size = _transformTexture.width;
            var pixel = matrixIndex / size * 4 * size + matrixIndex % size;
            row0 += (Vector4) transforms[pixel] * weight;
            row1 += (Vector4) transforms[pixel + size] * weight;
            row2 += (Vector4) transforms[pixel + size * 2] * weight;
        }

#if UNITY_EDITOR

        // Run from BakedGPUAnimationEditor's Bake button
        public void BakeAnimation()
        {
            if (_targetObject == null)
            {
                Debug.LogError("Target GameObject must be assigned.");
                return;
            }


            var instance = Instantiate(_targetObject);
            var skinnedMeshRenderer = instance.GetComponentInChildren<SkinnedMeshRenderer>();

            if (skinnedMeshRenderer == null)
            {
                Debug.LogError("Skinned Mesh Renderer not found in the target GameObject.");
                DestroyImmediate(instance);
                return;
            }

            var bakedMesh = Instantiate(skinnedMeshRenderer.sharedMesh);

            var vertices = bakedMesh.vertices;
            var vertexCount = vertices.Length;
            var boneWeights = bakedMesh.boneWeights;

            var boneLookupTexture = new Texture2D(_boneTextureSize, _boneTextureSize, TextureFormat.RGBAFloat, false)
            {
                filterMode = FilterMode.Point,
                wrapMode = TextureWrapMode.Clamp
            };

            var boneWeightTexture = new Texture2D(_boneTextureSize, _boneTextureSize, TextureFormat.RGBAFloat, false)
            {
                filterMode = FilterMode.Point,
                wrapMode = TextureWrapMode.Clamp
            };

            var maxVertexCount = _boneTextureSize * _boneTextureSize;

            if (vertexCount > maxVertexCount)
            {
                Debug.LogError($"Bone texture overflow - {vertexCount}/{maxVertexCount}");
                DestroyImmediate(instance);
                return;
            }

            for (var i = 0; i < vertexCount; i++)
            {
                var x = i % _boneTextureSize;
                var y = i / _boneTextureSize;

                var weight = boneWeights[i];

                // Store bone indices in the lookup texture
                var indices = new Color(
                    weight.boneIndex0,
                    weight.boneIndex1,
                    weight.boneIndex2,
                    weight.boneIndex3);

                // Store bone weights in the weight texture
                var weights = new Color(
                    weight.weight0,
                    weight.weight1,
                    weight.weight2,
                    weight.weight3);

                // Write to textures
                boneLookupTexture.SetPixel(x, y, indices);
                boneWeightTexture.SetPixel(x, y, weights);
            }

            boneLookupTexture.Apply();
            boneWeightTexture.Apply();

            var maskTexture = new Texture2D(_maskTextureSize, _maskTextureSize, TextureFormat.RGBAFloat, false)
            {
                filterMode = FilterMode.Point,
                wrapMode = TextureWrapMode.Clamp
            };

            var bones = skinnedMeshRenderer.bones;
            _boneCount = bones.Length;

            var totalMaskRowsNeeded = _configs.Length * _boneCount;
            var totalMaskRowsAvailable = _maskTextureSize * _maskTextureSize;

            if (totalMaskRowsNeeded > totalMaskRowsAvailable)
            {
                Debug.LogError($"Mask texture overflow - {totalMaskRowsAvailable}/{totalMaskRowsNeeded}");
                DestroyImmediate(instance);
                return;
            }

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
                    var bone = skinnedMeshRenderer.bones[j];
                    var path = GetTransformPathRelativeTo(instance.transform, bone);

                    var active = !maskLookup.TryGetValue(path, out var masked) || masked;
                    var x = maskIndex % _maskTextureSize;
                    var y = maskIndex / _maskTextureSize;
                    maskTexture.SetPixel(x, y, new Color(active ? 1f : 0f, 0, 0, 0));
                    maskIndex++;
                }
            }

            maskTexture.Apply();

            var transformTexture =
                new Texture2D(_transformTextureSize, _transformTextureSize, TextureFormat.RGBAFloat, false)
                {
                    filterMode = FilterMode.Point,
                    wrapMode = TextureWrapMode.Clamp
                };

            var clipsLength = _configs.Length;
            var clipData = new Matrix4x4[clipsLength][,];
            _clipMetaData = new ClipMetaData[clipsLength];

            var totalFrameCount = 0;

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

                animationClip.SampleAnimation(instance, 0f);
                var rootBonePosition = skinnedMeshRenderer.rootBone.position;

                for (var j = 0; j < frameCount; j++)
                {
                    var t = j * dt;

                    var oldWrapMode = animationClip.wrapMode;
                    animationClip.wrapMode = WrapMode.Clamp;
                    animationClip.SampleAnimation(instance, t);
                    animationClip.wrapMode = oldWrapMode;

                    if (_lockRootBone)
                    {
                        skinnedMeshRenderer.rootBone.position = rootBonePosition;
                    }

                    for (var k = 0; k < _boneCount; k++)
                    {
                        var bone = skinnedMeshRenderer.bones[k];
                        var bindPose = bakedMesh.bindposes[k];
                        var matrix = bone.localToWorldMatrix * bindPose;
                        clipData[i][j, k] = matrix;
                    }
                }
            }

            var totalMatrixCount = totalFrameCount * _boneCount;
            var totalRowsNeeded = totalMatrixCount * 4;
            var totalRowsAvailable = _transformTextureSize * _transformTextureSize;

            if (totalRowsNeeded > totalRowsAvailable)
            {
                Debug.LogError($"Transform texture overflow - {totalRowsAvailable}/{totalRowsNeeded}");
                DestroyImmediate(instance);
                return;
            }

            var matrixIndex = 0;

            for (var i = 0; i < clipsLength; i++)
            {
                var clipFrames = _clipMetaData[i].FrameCount;

                for (var j = 0; j < clipFrames; j++)
                {
                    for (var k = 0; k < _boneCount; k++)
                    {
                        var m = clipData[i][j, k];
                        var x = matrixIndex % _transformTextureSize;
                        var y = matrixIndex / _transformTextureSize * 4;

                        transformTexture.SetPixel(x, y, new Color(m.m00, m.m01, m.m02, m.m03));
                        transformTexture.SetPixel(x, y + 1, new Color(m.m10, m.m11, m.m12, m.m13));
                        transformTexture.SetPixel(x, y + 2, new Color(m.m20, m.m21, m.m22, m.m23));
                        transformTexture.SetPixel(x, y + 3, new Color(m.m30, m.m31, m.m32, m.m33));

                        matrixIndex++;
                    }
                }
            }

            transformTexture.Apply();

            DeleteAllSubAssets();

            SaveAsSubAsset(ref _boneLookupTexture, boneLookupTexture, "BoneLookupTexture");
            SaveAsSubAsset(ref _boneWeightTexture, boneWeightTexture, "BoneWeightTexture");
            SaveAsSubAsset(ref _boneMaskTexture, maskTexture, "BoneMaskTexture");
            SaveAsSubAsset(ref _transformTexture, transformTexture, "TransformTexture");
            SaveAsSubAsset(ref _bakedMesh, bakedMesh, "BakedMesh");

            DestroyImmediate(instance);

            Debug.Log("Baking complete! Assets saved.");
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
