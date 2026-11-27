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

        [Serializable]
        public class AnimationConfig
        {
            public AnimationClip Clip;
            public AvatarMask Mask;
            [Tooltip("Leave the blend shapes to lower slots even if this clip animates them")]
            public bool IgnoreBlendShapes;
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
            int bone,
            int clip,
            float time,
            float weight,
            ref Vector4 row0,
            ref Vector4 row1,
            ref Vector4 row2)
        {
            GetFramePair(_clipMetaData[clip], time, out var frameA, out var frameB, out var t);
            AddFrameRows(transforms, frameA * _boneCount + bone, weight * (1f - t), ref row0, ref row1, ref row2);
            AddFrameRows(transforms, frameB * _boneCount + bone, weight * t, ref row0, ref row1, ref row2);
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

            if (!BakeBlendShapes(instance.transform, skinnedMeshRenderer, bakedMesh, totalFrameCount,
                    out var shapeRangeTexture, out var shapeDeltaTexture, out var shapeWeightTexture))
            {
                DestroyImmediate(instance);
                return;
            }

            // The shaders read the baked deltas instead, so the mesh's own copy would only cost memory
            bakedMesh.ClearBlendShapes();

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

            DestroyImmediate(instance);

            Debug.Log("Baking complete! Assets saved.");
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
            var texture = new Texture2D(size, size, TextureFormat.RGBAFloat, false)
            {
                filterMode = FilterMode.Point,
                wrapMode = TextureWrapMode.Clamp
            };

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
