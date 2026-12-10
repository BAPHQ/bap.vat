using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace BAP.VAT
{
    // Draws up to Capacity instances of a BakedGPUAnimation's mesh. Fill Instances (ObjectToWorld and the animation
    // slots) then call Render: the blend compute pass (GPUSkinner_Blend) turns each instance's slots into world space
    // bone matrices once per bone, and the materials' passes skin from those (GPUSkinner.hlsl), drawn with
    // RenderMeshPrimitives so SV_InstanceID indexes the buffers. Materials are copied, one per submesh.
    public sealed class GPUSkinner : IDisposable
    {
        public const string KERNEL = "BlendBones";
        public const string SHAPE_KERNEL = "BlendShapes";
        // Declared by materials that support blend shapes: #pragma multi_compile_local _ BAP_VAT_BLENDSHAPES
        public const string BLEND_SHAPES_KEYWORD = "BAP_VAT_BLENDSHAPES";

        private const int THREAD_GROUP_SIZE = 64;
        private const int CLIP_STRIDE = 16;
        private const int BONE_STRIDE = 48;

        // Blend pass properties
        private static readonly int INSTANCE_DATA = Shader.PropertyToID("instance_data");
        private static readonly int CLIP_DATA = Shader.PropertyToID("clip_data");
        private static readonly int BONE_MATRICES = Shader.PropertyToID("bone_matrices");
        private static readonly int TRANSFORM_TEX = Shader.PropertyToID("transform_tex");
        private static readonly int BONE_MASK_TEX = Shader.PropertyToID("bone_mask_tex");
        private static readonly int INSTANCE_COUNT = Shader.PropertyToID("instance_count");
        private static readonly int BONE_COUNT = Shader.PropertyToID("bone_count");
        private static readonly int TRANSFORM_TEX_SIZE = Shader.PropertyToID("transform_tex_size");
        private static readonly int MASK_TEX_SIZE = Shader.PropertyToID("mask_tex_size");
        private static readonly int SHAPE_WEIGHT_TEX = Shader.PropertyToID("shape_weight_tex");
        private static readonly int SHAPE_WEIGHTS = Shader.PropertyToID("shape_weights");
        private static readonly int SHAPE_COUNT = Shader.PropertyToID("shape_count");
        private static readonly int SHAPE_WEIGHT_TEX_SIZE = Shader.PropertyToID("shape_weight_tex_size");
        // GPUBonePool sets this on the shared compute shader, so the skinner clears it each dispatch
        private static readonly int SKIP_UNWEIGHTED = Shader.PropertyToID("skip_unweighted");

        // Material properties
        private static readonly int BONE_LOOKUP_TEX = Shader.PropertyToID("bone_lookup_tex");
        private static readonly int BONE_WEIGHT_TEX = Shader.PropertyToID("bone_weight_tex");
        private static readonly int BONE_TEX_SIZE = Shader.PropertyToID("bone_tex_size");
        private static readonly int SHAPE_RANGE_TEX = Shader.PropertyToID("shape_range_tex");
        private static readonly int SHAPE_DELTA_TEX = Shader.PropertyToID("shape_delta_tex");
        private static readonly int SHAPE_DELTA_TEX_SIZE = Shader.PropertyToID("shape_delta_tex_size");

        private readonly BakedGPUAnimation _animation;
        private readonly ComputeShader _blendShader;
        private readonly int _kernel;
        private readonly int _shapeKernel;
        private readonly int _shapeCount;
        private readonly RenderParams[] _renderParams;
        private GraphicsBuffer _instanceBuffer;
        private GraphicsBuffer _clipBuffer;
        private GraphicsBuffer _boneBuffer;
        // Only when the asset baked blend shapes
        private GraphicsBuffer _shapeWeightBuffer;

        public BakedGPUAnimation Animation => _animation;
        public int Capacity { get; }
        // Filled by the caller each frame, Render uploads the first count
        public GPUSkinnerInstance[] Instances { get; }
        // Copies of the baked mesh and the materials, owned (and destroyed) by the skinner
        public Mesh Mesh { get; }
        public Material[] Materials { get; }
        // How far the mesh reaches from an instance's origin at scale 1, for draw bounds
        public float MeshReach { get; }
        // Whether the asset baked blend shapes, and so whether the blend shape pass runs
        public bool HasBlendShapes => _shapeCount > 0;

        public GPUSkinner(
            BakedGPUAnimation animation,
            ComputeShader blendShader,
            Material[] materials,
            int capacity,
            ShadowCastingMode shadowCastingMode = ShadowCastingMode.Off,
            bool receiveShadows = false)
        {
            _animation = animation;
            _blendShader = blendShader;
            _kernel = blendShader.FindKernel(KERNEL);
            Capacity = capacity;
            Instances = new GPUSkinnerInstance[capacity];
            Mesh = UnityEngine.Object.Instantiate(animation.BakedMesh);

            var bounds = Mesh.bounds;
            _shapeCount = animation.BlendShapeCount;
            MeshReach = bounds.center.magnitude + bounds.extents.magnitude + (HasBlendShapes ? animation.BlendShapeReach : 0f);

            // Clip start frame, frame count and whether it loops
            var metaData = animation.MetaData;
            var clips = new Vector4[metaData.Length];

            for (var i = 0; i < metaData.Length; i++)
            {
                clips[i] = new Vector4(metaData[i].StartFrame, metaData[i].FrameCount, metaData[i].Loop ? 1f : 0f,
                    metaData[i].DrivesBlendShapes ? 1f : 0f);
            }

            _clipBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(clips.Length, 1), CLIP_STRIDE);
            _clipBuffer.SetData(clips);
            _instanceBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, GPUSkinnerInstance.STRIDE);
            _boneBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity * animation.BoneCount, BONE_STRIDE);

            if (HasBlendShapes)
            {
                _shapeKernel = blendShader.FindKernel(SHAPE_KERNEL);
                _shapeWeightBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity * _shapeCount, sizeof(float));
            }

            Materials = new Material[materials.Length];
            _renderParams = new RenderParams[materials.Length];

            for (var i = 0; i < materials.Length; i++)
            {
                var material = new Material(materials[i]);
                material.SetBuffer(INSTANCE_DATA, _instanceBuffer);
                material.SetBuffer(BONE_MATRICES, _boneBuffer);
                material.SetTexture(BONE_LOOKUP_TEX, animation.BoneLookupTexture);
                material.SetTexture(BONE_WEIGHT_TEX, animation.BoneWeightTexture);
                material.SetInteger(BONE_TEX_SIZE, animation.BoneLookupTexture.width);
                material.SetInteger(BONE_COUNT, animation.BoneCount);
                SetupBlendShapes(material, animation);
                Materials[i] = material;

                _renderParams[i] = new RenderParams(material)
                {
                    shadowCastingMode = shadowCastingMode,
                    receiveShadows = receiveShadows
                };
            }
        }

        // Turns the blend shape variant on, and binds its data, only when there are blend shapes. Off, the shader compiles
        // to the plain skinning variant and none of this is bound.
        private void SetupBlendShapes(Material material, BakedGPUAnimation animation)
        {
            var keyword = material.shader.keywordSpace.FindKeyword(BLEND_SHAPES_KEYWORD);

            if (!keyword.isValid)
            {
                if (HasBlendShapes)
                {
                    Debug.LogWarning($"{animation.name} has blend shapes, but shader {material.shader.name} doesn't " +
                                     $"declare {BLEND_SHAPES_KEYWORD}, so they won't show. Add: " +
                                     $"#pragma multi_compile_local _ {BLEND_SHAPES_KEYWORD}");
                }

                return;
            }

            material.SetKeyword(keyword, HasBlendShapes);

            if (!HasBlendShapes)
            {
                return;
            }

            material.SetBuffer(SHAPE_WEIGHTS, _shapeWeightBuffer);
            material.SetTexture(SHAPE_RANGE_TEX, animation.ShapeRangeTexture);
            material.SetTexture(SHAPE_DELTA_TEX, animation.ShapeDeltaTexture);
            material.SetInteger(SHAPE_DELTA_TEX_SIZE, animation.ShapeDeltaTexture.width);
            material.SetInteger(SHAPE_COUNT, _shapeCount);
        }

        // Turns the URP passes a skinned material doesn't need off, they each cost a skinning pass per instance
        public static void ConfigurePasses(
            Material material,
            bool shadowCaster,
            bool depthNormals,
            bool depthOnly,
            bool motionVectors,
            bool gBuffer)
        {
            material.SetShaderPassEnabled("ShadowCaster", shadowCaster);
            material.SetShaderPassEnabled("DepthNormals", depthNormals);
            material.SetShaderPassEnabled("DepthNormalsOnly", depthNormals);
            material.SetShaderPassEnabled("DepthOnly", depthOnly);
            material.SetShaderPassEnabled("MotionVectors", motionVectors);
            material.SetShaderPassEnabled("GBuffer", gBuffer);
        }

        // Blends and draws the first count instances. worldBounds must hold every instance's mesh, see MeshReach.
        public void Render(int count, Bounds worldBounds)
        {
            count = Mathf.Min(count, Capacity);

            if (count <= 0)
            {
                return;
            }

            _instanceBuffer.SetData(Instances, 0, 0, count);

            // The compute shader is shared by every skinner, so bind this one's resources each dispatch
            var boneCount = _animation.BoneCount;
            _blendShader.SetBuffer(_kernel, INSTANCE_DATA, _instanceBuffer);
            _blendShader.SetBuffer(_kernel, CLIP_DATA, _clipBuffer);
            _blendShader.SetBuffer(_kernel, BONE_MATRICES, _boneBuffer);
            _blendShader.SetTexture(_kernel, TRANSFORM_TEX, _animation.TransformTexture);
            _blendShader.SetTexture(_kernel, BONE_MASK_TEX, _animation.BoneMaskTexture);
            _blendShader.SetInt(INSTANCE_COUNT, count);
            _blendShader.SetInt(BONE_COUNT, boneCount);
            _blendShader.SetInt(TRANSFORM_TEX_SIZE, _animation.TransformTexture.width);
            _blendShader.SetInt(MASK_TEX_SIZE, _animation.BoneMaskTexture.width);
            _blendShader.SetInt(SKIP_UNWEIGHTED, 0);
            _blendShader.Dispatch(_kernel, (count * boneCount + THREAD_GROUP_SIZE - 1) / THREAD_GROUP_SIZE, 1, 1);

            if (HasBlendShapes)
            {
                _blendShader.SetBuffer(_shapeKernel, INSTANCE_DATA, _instanceBuffer);
                _blendShader.SetBuffer(_shapeKernel, CLIP_DATA, _clipBuffer);
                _blendShader.SetBuffer(_shapeKernel, SHAPE_WEIGHTS, _shapeWeightBuffer);
                _blendShader.SetTexture(_shapeKernel, SHAPE_WEIGHT_TEX, _animation.ShapeWeightTexture);
                _blendShader.SetInt(SHAPE_COUNT, _shapeCount);
                _blendShader.SetInt(SHAPE_WEIGHT_TEX_SIZE, _animation.ShapeWeightTexture.width);
                _blendShader.Dispatch(_shapeKernel, (count * _shapeCount + THREAD_GROUP_SIZE - 1) / THREAD_GROUP_SIZE, 1, 1);
            }

            for (var i = 0; i < _renderParams.Length; i++)
            {
                _renderParams[i].worldBounds = worldBounds;
                Graphics.RenderMeshPrimitives(_renderParams[i], Mesh, i, count);
            }
        }

        public void Dispose()
        {
            _instanceBuffer?.Release();
            _clipBuffer?.Release();
            _boneBuffer?.Release();
            _shapeWeightBuffer?.Release();
            _shapeWeightBuffer = null;
            _instanceBuffer = null;
            _clipBuffer = null;
            _boneBuffer = null;

            for (var i = 0; i < Materials.Length; i++)
            {
                Destroy(Materials[i]);
            }

            Destroy(Mesh);
        }

        private static void Destroy(UnityEngine.Object obj)
        {
            if (obj == null)
            {
                return;
            }

            if (Application.isPlaying)
            {
                UnityEngine.Object.Destroy(obj);
            }
            else
            {
                UnityEngine.Object.DestroyImmediate(obj);
            }
        }
    }
}
