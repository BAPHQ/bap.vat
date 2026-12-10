using UnityEditor;
using UnityEngine;

namespace BAP.VAT.Editor
{
    // Bake settings up top, then the Bake button, then the baked outputs read only
    [CustomEditor(typeof(BakedGPUAnimation))]
    public class BakedGPUAnimationEditor : UnityEditor.Editor
    {
        private static readonly string[] SETTINGS =
        {
            "_targetObject", "_skeletonRootPath", "_configs", "_frameRate", "_lockRootBone", "_boneTextureSize", "_maskTextureSize",
            "_transformTextureSize", "_bakeBlendShapes"
        };

        private static readonly string[] OUTPUTS =
        {
            "_bakedMesh", "_boneLookupTexture", "_boneWeightTexture", "_boneMaskTexture", "_transformTexture",
            "_boneCount", "_clipMetaData", "_blendShapeNames", "_blendShapeReach", "_shapeRangeTexture",
            "_shapeDeltaTexture", "_shapeWeightTexture", "_boneNames"
        };

        public override void OnInspectorGUI()
        {
            serializedObject.Update();

            for (var i = 0; i < SETTINGS.Length; i++)
            {
                EditorGUILayout.PropertyField(serializedObject.FindProperty(SETTINGS[i]), true);
            }

            serializedObject.ApplyModifiedProperties();

            EditorGUILayout.Space();

            if (GUILayout.Button("Bake", GUILayout.Height(32)))
            {
                ((BakedGPUAnimation) target).BakeAnimation();
                serializedObject.Update();
            }

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Baked", EditorStyles.boldLabel);

            using (new EditorGUI.DisabledScope(true))
            {
                for (var i = 0; i < OUTPUTS.Length; i++)
                {
                    EditorGUILayout.PropertyField(serializedObject.FindProperty(OUTPUTS[i]), true);
                }
            }
        }
    }
}
