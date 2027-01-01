import { tr } from "../i18n";
export type ModelCatalog = "models" | "personal_models" | "extended_onnx";
export interface ModelText {
  name: string;
  description: string;
  licenseNotice: string;
  turingNotes?: string;
}

// The same id may describe different weights and terms in different manifests.
export const catalogText: Record<ModelCatalog, Record<string, ModelText>> = {
  models: {
    "birefnet-lite-fp16": {
      name: "BiRefNet-lite (FP16)",
      get description() { return tr("modelText.light1024PxHairMatteAvoids"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "birefnet-portrait-fp16": {
      name: "BiRefNet-portrait (FP16)",
      get description() { return tr("modelText.portraitHairAlphaWithSoftFlyaways"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "birefnet-hr-matting": {
      name: "BiRefNet-HR Matting (2048px)",
      get description() { return tr("modelText.2048PxHairAlphaFor16"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "depth-anything-v2-small-int8": {
      name: "Depth Anything V2 Small (INT8)",
      get description() { return tr("modelText.int8DepthForCpuOrIntegrated"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "depth-anything-v2-small-fp16": {
      name: "Depth Anything V2 Small (FP16)",
      get description() { return tr("modelText.fastFp16DepthForLowVram"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "depth-anything-v3-small-int8": {
      name: "Depth Anything 3 Small (INT8)",
      get description() { return tr("modelText.depthAnything3MonocularDepthApache"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "depth-anything-v3-mono-large-q4f16": {
      name: "Depth Anything 3 Mono-Large (Q4F16)",
      get description() { return tr("modelText.depthAnything3MonoLargeWith"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "depth-anything-v3-mono-large-fp16": {
      name: "Depth Anything 3 Mono-Large (FP16)",
      get description() { return tr("modelText.depthAnything3MonoLargeFp16"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "migan-inpaint-512": {
      name: "MI-GAN Structure Inpaint (512)",
      get description() { return tr("modelText.fast27MbInpaintingForCpu"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "lama-inpaint-large": {
      name: "LaMa-Large Structure Inpaint",
      get description() { return tr("modelText.largeAreaFfcInpaintingReducesSmearing"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "metric3d-v2-vits-normal-fp16": {
      get name() { return tr("modelText.metric3dV2VitSNormalsFp16"); },
      get description() { return tr("modelText.vitSmallEstimatesNormalsInPlace"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "metric3d-v2-vitl-normal-fp16": {
      get name() { return tr("modelText.metric3dV2VitLNormalsFp16"); },
      get description() { return tr("modelText.preciseVitLargeNormalsForLow"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "scunet-psnr-denoise": {
      get name() { return tr("modelText.scunetPsnrFineDenoise"); },
      get description() { return tr("modelText.tiledSwinConvUnetForHigh"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "nafnet-sidd-width64": {
      get name() { return tr("modelText.nafnetSidd64Denoise"); },
      get description() { return tr("modelText.width64SensorDenoisePreservesSkin"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "nafnet-gopro-deblur": {
      get name() { return tr("modelText.nafnetGopro64MildDeblur"); },
      get description() { return tr("modelText.seamlessTiledCorrectionForShakeAnd"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "seedvr2-3b-q4km": {
      get name() { return tr("modelText.seedvr23bOneStepUpscalingGguf"); },
      get description() { return tr("modelText.bytedanceOneStepDiffusionRestorationAnd"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "seedvr2-7b-q6k": {
      get name() { return tr("modelText.seedvr27bOneStepUpscalingGguf"); },
      get description() { return tr("modelText.bytedance6BitDiffusionRecoveryFor"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "seedvr2-7b-q8": {
      get name() { return tr("modelText.seedvr27bCloudUpscaleQ80"); },
      get description() { return tr("modelText.fullFrameCloudRestorationForT5"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "yunet-face-detector": {
      get name() { return tr("modelText.yunetFaceDetection"); },
      get description() { return tr("modelText.opencvZooDetectorForDistantOr"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "schp-atr-18-int8": {
      get name() { return tr("modelText.schpAtr18BodyParsingInt8"); },
      get description() { return tr("modelText.18ClothingSkinHairAndShoe"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "fairface-age-vit-int8": {
      get name() { return tr("modelText.fairfaceVitAgeAndGenderSafeguards"); },
      get description() { return tr("modelText.lightweightAgeProtectionForChildrenAnd"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "fairface-age-vit-fp16": {
      get name() { return tr("modelText.fairfaceVitAgeAndGenderSafeguards2"); },
      get description() { return tr("modelText.fairfaceCcBy40Trained"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "upernet-convnext-tiny-ade20k": {
      get name() { return tr("modelText.upernetConvnextTinyAde20k150Class"); },
      get description() { return tr("modelText.mitAlternativeToNoncommercialSegformerB5"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "sam2-1-hiera-tiny": {
      get name() { return tr("modelText.metaSam21HieraTiny"); },
      get description() { return tr("modelText.instantPointAndBoxMasksWith"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "siglip2-base-vision-fp16": {
      name: "Google SigLIP 2 Base Vision (FP16)",
      get description() { return tr("modelText.siglip2EmbeddingsForScenesBurst"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "siglip2-large-vision-fp16": {
      name: "Google SigLIP 2 Large-384 Vision (FP16)",
      get description() { return tr("modelText.siglip2Large384PxVisual"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "siglip2-so400m-vision-fp16": {
      name: "Google SigLIP 2 SO400M-384 Vision (FP16)",
      get description() { return tr("modelText.siglip2So400mForLargeScale"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "qwen-image-edit-2511-q4km": {
      name: "Qwen-Image-Edit-2511 (20B GGUF Q4_K_M)",
      get description() { return tr("modelText.20bPromptEditingWithGroupIdentity"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "qwen-image-edit-2511-bf16": {
      get name() { return tr("modelText.qwenImageEdit251120bCloud"); },
      get description() { return tr("modelText.fullBf16PromptEditingForT5"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "gemma-4-e4b-q4km": {
      get name() { return tr("modelText.googleGemma4E4bEditAssistant"); },
      get description() { return tr("modelText.deepmindVlmForPhotoAnalysisAnd"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "qwen3-vl-8b-q4km": {
      get name() { return tr("modelText.qwen3Vl8bPhotoAssistantQ4"); },
      get description() { return tr("modelText.chinesePhotographyGuidanceAndPreciseRegion"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "gemma-4-26b-a4b-q4km": {
      get name() { return tr("modelText.googleGemma426bA4bMoe"); },
      get description() { return tr("modelText.sparseVisualMoeFor1624"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "gemma-4-31b-q8": {
      get name() { return tr("modelText.googleGemma431bPhotoAssistant"); },
      get description() { return tr("modelText.cloudPhotographyPlanningAndAestheticAnalysis"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "vitpose-base-fp16": {
      get name() { return tr("modelText.vitposeBase17PointPoseFp16"); },
      get description() { return tr("modelText.subpixelPoseHeatmapsImproveSideViews"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
    "dinov2-small-fp16": {
      get name() { return tr("modelText.metaDinov2SmallIdentityAndLocal"); },
      get description() { return tr("modelText.42Mb384DimensionalFeaturesFor"); },
      get licenseNotice() { return tr("modelText.commercialUseSubjectToLicenseAnd"); },
    },
  },
  extended_onnx: {
    "bisenet-face-parsing": {
      get name() { return tr("modelText.bisenet19ClassFaceAndHairline"); },
      get description() { return tr("modelText.extendedModeCelebamaskHqParsingFor"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "segformer-b5-face-parsing-q8": {
      get name() { return tr("modelText.segformerB519ClassFaceInt8"); },
      get description() { return tr("modelText.quantizedFaceAndHairlineParsingFor"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "segformer-b5-face-parsing-fp16": {
      get name() { return tr("modelText.segformerB519ClassFaceAnd"); },
      get description() { return tr("modelText.pixelLevelParsingOfForeheadHairline"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "codeformer-fp16": {
      get name() { return tr("modelText.codeformerFaceRestorationFp16"); },
      get description() { return tr("modelText.restoreBlurryOrLowResolutionFaces"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "codeformer-fp32": {
      get name() { return tr("modelText.codeformerFaceRestorationFp32"); },
      get description() { return tr("modelText.fullPrecisionFaceRecoveryForCamera"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "sapiens-seg-03b-fp16": {
      get name() { return tr("modelText.metaSapiensSeg03b28"); },
      get description() { return tr("modelText.extendedParsingOfLimbsHandsClothes"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "depth-anything-v2-base-fp16": {
      name: "Depth Anything V2 Base (FP16)",
      get description() { return tr("modelText.optionalDepthModelCompatibleWithCached"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "moge-2-vits-normal": {
      get name() { return tr("modelText.moge2VitSSurfaceNormals"); },
      get description() { return tr("modelText.optional3dNormalsCompatibleWithOlder"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "scrfd-10g-kps": {
      get name() { return tr("modelText.scrfd10gMultiScaleFaceDetection"); },
      get description() { return tr("modelText.960PxHighRecallFacesAnd"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "segformer-b5-ade20k-fp16": {
      get name() { return tr("modelText.segformerB5Ade20k150ClassesFp16"); },
      get description() { return tr("modelText.extended150ClassSceneSegmentationNvidia"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "sface-int8-face-embed": {
      get name() { return tr("modelText.sfaceMobilefacenetIdentityVectorsInt8"); },
      get description() { return tr("modelText.112Px128DimensionalVectorsFor"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "insightface-antelopev2-glintr100": {
      get name() { return tr("modelText.insightfaceAntelopev2ArcfaceR100Embeddings"); },
      get description() { return tr("modelText.512DimensionalResnet100EmbeddingsFor"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "realesr-general-x4v3": {
      get name() { return tr("modelText.realEsrganGeneralX4v3FastUpscale"); },
      get description() { return tr("modelText.46MbDetailRecoveryFor"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
    "rtmpose-m-wholebody": {
      get name() { return tr("modelText.rtmposeM133PointBodyHand"); },
      get description() { return tr("modelText.optional133PointFullBodyHand"); },
      get licenseNotice() { return tr("modelText.personalNoncommercialUseOnly"); },
    },
  },
  personal_models: {
    "beautygrpo-flux1-kontext-q4": {
      name: "BeautyGRPO (FLUX.1-Kontext-dev Q4_K_M + LoRA)",
      get description() { return tr("modelText.rlTunedRealisticEastAsianPortrait"); },
      get licenseNotice() { return tr("modelText.personalResearchAndNoncommercialRetouchOnly"); },
      get turingNotes() { return tr("modelText.rtx20808GbSm75"); },
    },
    "flux3-klein-5.6b-q4": {
      name: "FLUX.3 Image Klein (5.6B GGUF Q4_K_M)",
      get description() { return tr("modelText.fast56bOfflineEditingOn"); },
      get licenseNotice() { return tr("modelText.freeForPersonalNoncommercialUseEligible"); },
      get turingNotes() { return tr("modelText.56bOverTwiceAsFast"); },
    },
    "qwen-image-2.1-7b-q4": {
      get name() { return tr("modelText.qwenImage21Turbo7b"); },
      get description() { return tr("modelText.7bPersonalEditorWithNative2k"); },
      get licenseNotice() { return tr("modelText.qwenImage21IsFor"); },
      get turingNotes() { return tr("modelText.rtx20808GbNeedsDisk"); },
    },
    "qwen-image-edit-2511-q4": {
      name: "Qwen-Image-Edit-2511 (20B GGUF Q4_K_M · Apache-2.0)",
      get description() { return tr("modelText.20bPromptAndGroupEditingWith"); },
      get licenseNotice() { return tr("modelText.apache20PersonalAndCommercial"); },
      get turingNotes() { return tr("modelText.for20bUseUltra1624"); },
    },
    "seedvr2-3b-q4": {
      get name() { return tr("modelText.seedvr23bGgufQ4KM"); },
      get description() { return tr("modelText.iclr2026OneStepDenoiseDeblur"); },
      get licenseNotice() { return tr("modelText.apache20CodeAndWeights"); },
      get turingNotes() { return tr("modelText.offlineDiffusionRecoveryOnRtx2080"); },
    },
    "birefnet-v2-fp16-local": {
      get name() { return tr("modelText.birefnetV2Dinov3LLocal1024"); },
      get description() { return tr("modelText.dinov3LHighResolutionMatteWith"); },
      get licenseNotice() { return tr("modelText.birefnetV2CodeAndHeadAre"); },
      get turingNotes() { return tr("modelText.about32GbVramOn"); },
    },
    "birefnet-v2-4k-cloud": {
      get name() { return tr("modelText.birefnetV2Native4k8kDinov3"); },
      get description() { return tr("modelText.native4096Px16BitAlpha"); },
      get licenseNotice() { return tr("modelText.mitCodeMetaDinov3License"); },
    },
    "sapiens2-seg-0.4b-fp16": {
      get name() { return tr("modelText.metaSapiens2Seg04b29"); },
      get description() { return tr("modelText.29ClassBodyAndFaceParsing"); },
      get licenseNotice() { return tr("modelText.royaltyFreeMetaSapiens2LicenseSurveillance"); },
      get turingNotes() { return tr("modelText.rtx20808Gb1024768"); },
    },
    "sapiens2-seg-5b-bf16-cloud": {
      get name() { return tr("modelText.metaSapiens2Seg5b507b"); },
      get description() { return tr("modelText.56LayersAnd507bParameters"); },
      get licenseNotice() { return tr("modelText.metaSapiens2LicenseProhibitsSurveillanceAnd"); },
    },
    "sapiens2-normal-5b-bf16-cloud": {
      get name() { return tr("modelText.metaSapiens2Normal5bCloudStudio"); },
      get description() { return tr("modelText.507b3dSurfaceNormalsFor"); },
      get licenseNotice() { return tr("modelText.metaSapiens2LicenseProhibitsSurveillanceAnd"); },
    },
    "sapiens2-pose-5b-bf16-cloud": {
      get name() { return tr("modelText.metaSapiens2Pose5b308Points"); },
      get description() { return tr("modelText.308BodyHandAndFacePoints"); },
      get licenseNotice() { return tr("modelText.metaSapiens2LicenseProhibitsSurveillanceAnd"); },
    },
    "moge3-vitg-cloud": {
      get name() { return tr("modelText.microsoftMoge3VitGRefined"); },
      get description() { return tr("modelText.aug2026Sparse3dUNet"); },
      get licenseNotice() { return tr("modelText.mitFreeForPersonalAndCommercial"); },
    },
    "depth-pro-2-h-plus-cloud": {
      get name() { return tr("modelText.appleDepthPro2H872m"); },
      get description() { return tr("modelText.fineHairAndEyelashBoundariesReduce"); },
      get licenseNotice() { return tr("modelText.noncommercialResearchOnlyCommercialAlternativeApache"); },
      get turingNotes() { return tr("modelText.872mBf16PreferColabL4A100"); },
    },
    "da3-mono-large-fp16": {
      get name() { return tr("modelText.depthAnything3MonoLargeApache"); },
      get description() { return tr("modelText.iclr2026MonocularDepthApache2"); },
      get licenseNotice() { return tr("modelText.apache20AppliesOnlyTo"); },
      get turingNotes() { return tr("modelText.offlineOpticalBokehWithFp16On"); },
    },
    "insightface-antelopev2-glintr100": {
      get name() { return tr("modelText.insightfaceAntelopev2Glintr100ArcfaceIdentityCheck"); },
      get description() { return tr("modelText.512DimensionalFaceEmbeddingsCheckIdentity"); },
      get licenseNotice() { return tr("modelText.insightfacePretrainedWeightsAreNoncommercialCommercial"); },
      get turingNotes() { return tr("modelText.light112112InputForOptionalonnxarcfaceembedder"); },
    },
    "faceage-clientscan-dinov3": {
      get name() { return tr("modelText.faceageClientscanDinov3LCoralAge"); },
      get description() { return tr("modelText.auc0953AgeMae3"); },
      get licenseNotice() { return tr("modelText.apache20ModelCardBackbone"); },
    },
    "sam3-interactive-seg": {
      get name() { return tr("modelText.metaSam331848m"); },
      get description() { return tr("modelText.selectReflectionsOnGlassesVeilsBystanders"); },
      get licenseNotice() { return tr("modelText.applyForMetaSamLicenseOn"); },
    },
    "objectclear-cvpr26-cloud": {
      get name() { return tr("modelText.objectclearCvpr2026ObjectsShadowsAnd"); },
      get description() { return tr("modelText.removePeopleAndClutterWithTheir"); },
      get licenseNotice() { return tr("modelText.ntuSLabLicense10"); },
    },
    "osdface-cvpr25-cloud": {
      get name() { return tr("modelText.osdfaceCvpr2025OneStepFace"); },
      get description() { return tr("modelText.oneStepDiffusionWithAVisual"); },
      get licenseNotice() { return tr("modelText.academicWeightsForPersonalNoncommercialUse"); },
    },
    "seedvr2-7b-fp16-cloud": {
      get name() { return tr("modelText.seedvr27bFullFp16UntiledUpscale"); },
      get description() { return tr("modelText.untiledUnquantizedCloudFp16For40"); },
      get licenseNotice() { return tr("modelText.apache20CommercialCloudDeployment"); },
    },
    "lbm-relighting-cloud": {
      get name() { return tr("modelText.lbmRelighting3bOneStepLatent"); },
      get description() { return tr("modelText.oneStepRelightingBlendedLocallyAt"); },
      get licenseNotice() { return tr("modelText.ccByNc40Noncommercial"); },
    },
    "krea2-raw-12b-bf16-cloud": {
      get name() { return tr("modelText.krea2Raw12bBf16Film"); },
      get description() { return tr("modelText.12bModelTunedForNaturalPortrait"); },
      get licenseNotice() { return tr("modelText.krea2CommunityLicenseReviewTerms"); },
    },
    "flux2-dev-32b-bf16-cloud": {
      get name() { return tr("modelText.flux2Dev32bBf16Cloud"); },
      get description() { return tr("modelText.32bDitForPortraitLightAnd"); },
      get licenseNotice() { return tr("modelText.fluxNonCommercialLicenseFp8For"); },
    },
    "qwen-image-edit-2511-bf16-cloud": {
      get name() { return tr("modelText.qwenImageEdit2511FullBf16"); },
      get description() { return tr("modelText.unquantizedBf16CloudEditingForIdentity"); },
      get licenseNotice() { return tr("modelText.apache20CommercialCloudPrompt"); },
    },
    "minimax-h3-image-33b-cloud": {
      get name() { return tr("modelText.minimaxH3Image331bNative"); },
      get description() { return tr("modelText.sixStepsToNative40964096"); },
      get licenseNotice() { return tr("modelText.minimaxH3ImageCommunityLicenseUser"); },
    },
    "hunyuan-image-3-80b-cloud": {
      get name() { return tr("modelText.hunyuanimage30Instruct80bMoe"); },
      get description() { return tr("modelText.80bMultimodalReasoningModelForComplex"); },
      get licenseNotice() { return tr("modelText.freeCommercialUseBelow100mMonthly"); },
    },
    "siglip2-so400m": {
      get name() { return tr("modelText.googleSiglip2So400mSemanticCulling"); },
      get description() { return tr("modelText.groupByContentSearchExpressionsAnd"); },
      get licenseNotice() { return tr("modelText.apache20License"); },
    },
    "gemma4-31b-vlm-cloud": {
      get name() { return tr("modelText.googleGemma431bItMultimodal"); },
      get description() { return tr("modelText.diagnoseBlemishesLightingAndSkinCasts"); },
      get licenseNotice() { return tr("modelText.apache20ForGemma4"); },
    },
  },
};

export function modelText(id: string, catalog?: ModelCatalog): ModelText | undefined {
  const items = catalogText[catalog ?? (Object.hasOwn(catalogText.models, id) ? "models" : "extended_onnx")];
  return Object.hasOwn(items, id) ? items[id] : undefined;
}

export function modelName(model: {id: string; name: string}) {
  return modelText(model.id)?.name ?? model.name;
}

// Apple profiles use unified memory and never the VRAM requirements in PC tier names.
export const appleTierNames: Readonly<Record<string, string>> = {
  get lite() { return tr("modelText.appleLite"); },
  get standard() { return tr("modelText.appleStandard"); },
  get pro() { return tr("modelText.applePro"); },
  get pro_max() { return tr("modelText.appleProMax"); },
  get ultra() { return tr("modelText.appleUltra"); },
};
