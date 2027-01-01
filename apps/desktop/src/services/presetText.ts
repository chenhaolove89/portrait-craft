import { tr } from "../i18n";
import type { ActivePresetSlot, PresetConfig, PresetV2 } from "../types/api";

// Display metadata only. Editors, downloads and sharing always receive the original object.
const classicDescriptions: Record<string, string> = {
  get cool_glow_portrait() { return tr("presetText.coolClearSkinWithLiftedFacial"); },
  get vivid_portrait() { return tr("presetText.rosySkinAndARichLayered"); },
  get studio_portrait() { return tr("presetText.editorialStudioRetouchingWithBalancedDodge"); },
  get commercial_portrait() { return tr("presetText.fullBodyToneMatchingDetailedDodge"); },
  get natural_portrait() { return tr("presetText.gentlyReducesTiredEyesAndShine"); },
  get natural_family() { return tr("presetText.warmNaturalLightAndLightBlemish"); },
  get child_safe() { return tr("presetText.childProtectionLocksReshapingAndLiquify"); },
  get backlit_warm() { return tr("presetText.tamesHighlightsAndFillsFacialShadows"); },
  get bridal_luminous() { return tr("presetText.gentleLightAndEvenCoolSkin"); },
  get korean_studio() { return tr("presetText.koreanStudioStyleWithDewySkin"); },
  get japanese_airy() { return tr("presetText.airyJapaneseHighKeyLightWith"); },
  get forest_fresh() { return tr("presetText.turnsHarshYellowFoliageDeepTeal"); },
  get film_editorial() { return tr("presetText.portraInspiredWarmthLiftedBlacksAnd"); },
  get vintage_hk() { return tr("presetText.1990sHongKongCinemaWithTeal"); },
  get night_neon_portrait() { return tr("presetText.reducesHighIsoNoiseLightsThe"); },
  get monochrome_editorial() { return tr("presetText.silverGelatinTonesAndASoft"); },
};

export function classicDescription(preset: PresetConfig) {
  return Object.hasOwn(classicDescriptions, preset.name) ? classicDescriptions[preset.name] : preset.description;
}

type PresetText = Pick<PresetV2, "name" | "category" | "description" | "tags">;
export const builtins: Record<string, PresetText> = {
  "builtin:portrait:natural_raw": {
    get name() { return tr("presetText.trueTexture"); }, get category() { return tr("editWorkbench.natural"); },
    get description() { return tr("presetText.minimalBlemishAndUnderEyeCleanup"); },
    get tags() { return [tr("presetText.natural"), tr("presetText.documentary"), tr("presetText.noReshaping")]; },
  },
  "builtin:portrait:family_warm": {
    get name() { return tr("presetText.atHome"); }, get category() { return tr("editWorkbench.natural"); },
    get description() { return tr("presetText.liftDullFacialTonesAndKeep"); },
    get tags() { return [tr("presetText.family"), tr("presetText.parentAndChild"), tr("presetText.everyday")]; },
  },
  "builtin:portrait:child_safe": {
    get name() { return tr("projectHubView.gentleForChildren"); }, get category() { return tr("presetText.childProtection"); },
    get description() { return tr("presetText.childLockDisablesAllReshapingAnd"); },
    get tags() { return [tr("presetText.children"), tr("presetMigrationDialog.childProtection"), tr("editWorkbench.natural2")]; },
  },
  "builtin:portrait:studio_editorial": {
    get name() { return tr("projectHubView.coutureStudio"); }, get category() { return tr("presetText.commercialStudio"); },
    get description() { return tr("presetText.studioRetouchingBalancesSkinClearsLens"); },
    get tags() { return [tr("presetText.studio"), tr("presetText.dodgeAndBurn"), tr("presetText.portrait")]; },
  },
  "builtin:portrait:commercial_glamour": {
    get name() { return tr("presetText.signatureEditorial"); }, get category() { return tr("presetText.commercialStudio"); },
    get description() { return tr("presetText.editorialRetouchingWithFullBodyTone"); },
    get tags() { return [tr("presetText.commercial"), tr("presetText.signature"), tr("presetText.editorial"), tr("presetText.fullBody")]; },
  },
  "builtin:portrait:porcelain_glow": {
    get name() { return tr("presetText.luminousSkin"); }, get category() { return tr("presetText.koreanPortraits"); },
    get description() { return tr("presetText.coolEvenSkinWithSoftPeach"); },
    get tags() { return [tr("presetText.coolIvory"), tr("presetText.dewy"), tr("presetText.korean"), tr("presetText.photoShoot")]; },
  },
  "builtin:portrait:bridal_radiance": {
    get name() { return tr("presetText.coutureBride"); }, get category() { return tr("presetText.bridalAndWedding"); },
    get description() { return tr("presetText.matchSkinAcrossTheNeckShoulders"); },
    get tags() { return [tr("editWorkbench.bridal2"), tr("presetText.bride"), tr("presetText.fullBody"), tr("presetText.formalwear")]; },
  },
  "builtin:portrait:male_sculpt": {
    get name() { return tr("presetText.definedMenSPortrait"); }, get category() { return tr("presetText.menSPortraits"); },
    get description() { return tr("presetText.keepStubbleAndSkinTextureControl"); },
    get tags() { return [tr("presetText.men"), tr("presetText.business"), tr("presetText.noFeminineMakeup"), tr("presetText.bold")]; },
  },
  "builtin:portrait:senior_grace": {
    get name() { return tr("presetText.naturalSenior"); }, get category() { return tr("editWorkbench.natural"); },
    get description() { return tr("presetText.refreshSkinToneSoftenHarshShadows"); },
    get tags() { return [tr("presetText.seniors"), tr("presetText.familyPortrait"), tr("editWorkbench.natural2")]; },
  },
  "builtin:portrait:id_clean": {
    get name() { return tr("presetText.idRetouch"); }, get category() { return tr("presetText.idAndHeadshots"); },
    get description() { return tr("presetText.cleanUpFlyawaysAndGlassesGlare"); },
    get tags() { return [tr("presetText.idPhoto"), tr("presetText.headshot"), tr("presetText.symmetry")]; },
  },
  "builtin:scene:neutral_base": {
    get name() { return tr("presetText.cameraOriginal"); }, get category() { return tr("presetText.neutralBase"); },
    get description() { return tr("presetText.resetSceneAndColorControlsTo"); },
    get tags() { return [tr("presetText.neutral"), tr("presetText.straightOutOfCamera"), tr("colorGradingWheels.reset")]; },
  },
  "builtin:scene:studio_grey": {
    get name() { return tr("parameterRegistry.studioGray"); }, get category() { return tr("presetText.studioPhotography"); },
    get description() { return tr("presetText.removeBackgroundDustSoftenHighlightsAnd"); },
    get tags() { return [tr("presetText.studio"), tr("presetText.refinedGray"), tr("presetText.commercial")]; },
  },
  "builtin:scene:high_key_pure": {
    get name() { return tr("presetText.highKeyWhite"); }, get category() { return tr("presetText.studioPhotography"); },
    get description() { return tr("presetText.keepDetailInWhiteGownsAnd"); },
    get tags() { return [tr("presetText.highKey"), tr("editWorkbench.bridal2"), tr("deliveryWatermarkNamingCard.white")]; },
  },
  "builtin:scene:golden_backlit": {
    get name() { return tr("presetText.goldenBacklight"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.recoverSkyHighlightsAndBrightenBacklit"); },
    get tags() { return [tr("presetText.backlight"), tr("presetText.sunset"), tr("presetText.warmGold")]; },
  },
  "builtin:scene:japanese_airy": {
    get name() { return tr("presetText.japaneseClarity"); }, get category() { return tr("presetText.freshJapaneseStyle"); },
    get description() { return tr("presetText.brightLowContrastTonesWithBlue"); },
    get tags() { return [tr("presetText.japanese"), tr("presetText.fresh"), tr("presetText.airy"), tr("presetText.blueTones")]; },
  },
  "builtin:scene:fuji_classic_chrome": {
    get name() { return tr("presetText.fujiTeal"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.aClassicChromeLookWithMuted"); },
    get tags() { return [tr("presetText.fuji"), tr("editWorkbench.film"), tr("presetText.teal"), tr("presetText.streetPhotography")]; },
  },
  "builtin:scene:kodak_portra_warm": {
    get name() { return tr("presetText.kodakGold"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.classicPortra400PortraitTonesWith"); },
    get tags() { return [tr("presetText.kodak"), "Portra", tr("editWorkbench.film"), tr("presetText.warm")]; },
  },
  "builtin:scene:forest_wedding": {
    get name() { return tr("presetText.woodlandWedding"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.deepenYellowGreenFoliageIntoRich"); },
    get tags() { return [tr("presetText.woodland"), tr("presetText.lawn"), tr("presetText.wedding"), tr("editWorkbench.outdoor")]; },
  },
  "builtin:scene:creamy_french": {
    get name() { return tr("presetText.frenchCream"); }, get category() { return tr("presetText.koreanCream"); },
    get description() { return tr("presetText.lowContrastWarmApricotTonesHazy"); },
    get tags() { return [tr("presetText.cream"), tr("presetText.french"), tr("presetText.korean"), tr("presetText.indoors")]; },
  },
  "builtin:scene:retro_hk_film": {
    get name() { return tr("presetText.vintageHongKong"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.1990sHongKongCinemaInspiredBy"); },
    get tags() { return [tr("presetText.hongKong"), tr("presetText.vintage"), tr("presetText.cinema"), tr("presetText.mood")]; },
  },
  "builtin:scene:cool_editorial": {
    get name() { return tr("presetText.coolAtmosphere"); }, get category() { return tr("presetText.studioPhotography"); },
    get description() { return tr("presetText.clearBlueBackgroundsAndLiftedFacial"); },
    get tags() { return [tr("presetText.cool"), tr("presetText.coolIvory"), tr("presetText.fashion"), tr("presetText.blueTones")]; },
  },
  "builtin:scene:night_neon": {
    get name() { return tr("presetText.nightNeon"); }, get category() { return tr("presetText.nightAtmosphere"); },
    get description() { return tr("presetText.reduceHighIsoNoiseFillThe"); },
    get tags() { return [tr("presetText.night"), tr("presetText.neon"), tr("presetText.streetPortrait"), tr("darkroomTonePanel.noiseReduction")]; },
  },
  "builtin:scene:oriental_ink": {
    get name() { return tr("presetText.classicalChinese"); }, get category() { return tr("presetText.chineseAesthetics"); },
    get description() { return tr("presetText.inkBlueShadowsRestrainedColorSoft"); },
    get tags() { return [tr("presetText.classical"), tr("presetText.hanfu"), tr("presetText.indigo"), tr("presetText.chineseStyle")]; },
  },
  "builtin:scene:monochrome_film": {
    get name() { return tr("presetText.expressiveMonochrome"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.sculptedSilverGelatinTonesBoldContrast"); },
    get tags() { return [tr("presetText.blackAndWhite"), tr("presetText.mood"), tr("presetText.silverGelatin"), tr("presetText.documentary")]; },
  },
  "builtin:scene:vivid_travel": {
    get name() { return tr("presetText.clearAndVivid"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.boostVibranceBlueSkiesAndDepth"); },
    get tags() { return [tr("presetText.travel"), tr("presetText.clear"), tr("presetText.vivid"), tr("editWorkbench.outdoor")]; },
  },
  "builtin:combo:commercial_studio_flagship": {
    get name() { return tr("presetText.signatureStudio"); }, get category() { return tr("presetText.commercialStudio"); },
    get description() { return tr("presetText.pairSignatureEditorialRetouchingWithStudio"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.studio"), tr("presetText.commercial")]; },
  },
  "builtin:combo:forest_wedding_suite": {
    get name() { return tr("presetText.outdoorWoodlandWedding"); }, get category() { return tr("presetText.bridalAndWedding"); },
    get description() { return tr("presetText.pairCoutureBrideWithRichWoodland"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("editWorkbench.bridal2"), tr("presetText.woodland")]; },
  },
  "builtin:combo:sunset_backlit_editorial": {
    get name() { return tr("presetText.sunsetPortrait"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.combineTrueTextureWithGoldenBacklight"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.backlight"), tr("presetText.sunset")]; },
  },
  "builtin:combo:japanese_airy_girl": {
    get name() { return tr("presetText.airyJapanesePortrait"); }, get category() { return tr("presetText.freshJapaneseStyle"); },
    get description() { return tr("presetText.pairLuminousSkinWithBrightBlue"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.japanese"), tr("presetText.fresh")]; },
  },
  "builtin:combo:family_child_safe": {
    get name() { return tr("presetText.gentleFamilyPortraits"); }, get category() { return tr("presetText.childProtection"); },
    get description() { return tr("presetText.combineChildProtectionWithWarmFrench"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.parentAndChild"), tr("communityPlazaView.childSafe")]; },
  },
  "builtin:combo:id_photo_standard": {
    get name() { return tr("presetText.standardIdPhoto"); }, get category() { return tr("presetText.idAndHeadshots"); },
    get description() { return tr("presetText.combineSubtleSymmetryAndGlareCorrection"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.idPhoto"), tr("presetText.headshot")]; },
  },
  "builtin:portrait:korean_glass_skin": {
    get name() { return tr("presetText.softKoreanGlow"); }, get category() { return tr("presetText.koreanPortraits"); },
    get description() { return tr("presetText.evenDewySkinWithMutedRose"); },
    get tags() { return [tr("presetText.korean"), tr("parameterRegistry.dewyGlow"), tr("presetText.lightMakeup"), tr("presetText.youthful")]; },
  },
  "builtin:portrait:chinese_bridal_xiuhe": {
    get name() { return tr("presetText.traditionalXiuheBride"); }, get category() { return tr("presetText.bridalAndWedding"); },
    get description() { return tr("presetText.porcelainSkinSatinRedLipsAnd"); },
    get tags() { return [tr("presetText.xiuhe"), tr("presetText.chineseWedding"), tr("presetText.chineseStyle"), tr("presetText.bride")]; },
  },
  "builtin:portrait:hk_vintage_bone": {
    get name() { return tr("presetText.hongKongContours"); }, get category() { return tr("presetText.retroHongKong"); },
    get description() { return tr("presetText.keep95OfSkinTextureAnd"); },
    get tags() { return [tr("presetText.hongKong"), tr("presetText.facialStructure"), tr("presetText.matteRedLips"), tr("presetText.vintage")]; },
  },
  "builtin:portrait:western_bronze_sculpt": {
    get name() { return tr("presetText.sculptedBronze"); }, get category() { return tr("presetText.commercialStudio"); },
    get description() { return tr("presetText.minimalBrighteningPreservesTanSkinWhile"); },
    get tags() { return [tr("presetText.western"), tr("presetText.bronzeSkin"), tr("presetText.contouring"), tr("presetText.editorial")]; },
  },
  "builtin:portrait:ceo_executive": {
    get name() { return tr("presetText.executivePortrait"); }, get category() { return tr("presetText.idAndHeadshots"); },
    get description() { return tr("presetText.keep96OfSkinTextureControl"); },
    get tags() { return [tr("presetText.business"), tr("presetText.executive"), tr("presetText.professional"), tr("presetText.suit")]; },
  },
  "builtin:portrait:maternity_newborn": {
    get name() { return tr("presetText.gentleMaternityAndBaby"); }, get category() { return tr("presetText.childProtection"); },
    get description() { return tr("presetText.childLockDisablesReshapingAndLiquify"); },
    get tags() { return [tr("presetText.maternity"), tr("presetText.newborn"), tr("presetText.motherAndBaby"), tr("presetMigrationDialog.childProtection")]; },
  },
  "builtin:portrait:campus_youth_clean": {
    get name() { return tr("presetText.freshCampusPortrait"); }, get category() { return tr("editWorkbench.natural"); },
    get description() { return tr("presetText.clearAcneMarksTameShineAnd"); },
    get tags() { return [tr("presetText.campus"), tr("presetText.graduation"), tr("presetText.youth"), tr("presetText.acneCleanup")]; },
  },
  "builtin:portrait:runway_fullbody_pro": {
    get name() { return tr("presetText.fullLengthFormalwear"); }, get category() { return tr("presetText.commercialStudio"); },
    get description() { return tr("presetText.editorialFacialRetouchingEvenSkinSubtle"); },
    get tags() { return [tr("presetText.fullBody"), tr("presetText.formalwear"), tr("presetText.bodyShaping"), tr("parameterRegistry.lengthenNeck")]; },
  },
  "builtin:scene:fuji_classic_neg": {
    get name() { return tr("presetText.fujiNcNegative"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.classicNegStyleWithFirmContrast"); },
    get tags() { return [tr("presetText.fuji"), "NC", tr("presetText.negativeFilm"), tr("editWorkbench.film")]; },
  },
  "builtin:scene:fuji_pro400h": {
    get name() { return tr("presetText.fujiPro400h"); }, get category() { return tr("presetText.freshJapaneseStyle"); },
    get description() { return tr("presetText.airyCyanHighlightsPaleBlueShadows"); },
    get tags() { return [tr("presetText.fuji"), "Pro400H", tr("editWorkbench.film"), tr("presetText.fresh")]; },
  },
  "builtin:scene:kodak_gold_200": {
    get name() { return tr("presetText.kodakGold200"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.amberSunlightAndSoftReddishShadows"); },
    get tags() { return [tr("presetText.kodak"), "Gold200", tr("presetText.warmYellow"), tr("editWorkbench.film")]; },
  },
  "builtin:scene:kodak_ektar_100": {
    get name() { return tr("presetText.vividKodakEktar"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.clearContrastDeepRedsAndBlues"); },
    get tags() { return [tr("presetText.kodak"), "Ektar", tr("presetText.highSaturation"), tr("editWorkbench.film")]; },
  },
  "builtin:scene:ricoh_gr_positive": {
    get name() { return tr("presetText.ricohGrPositive"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.aGrPositiveFilmLookWith"); },
    get tags() { return [tr("presetText.ricoh"), "GR", tr("presetText.positiveFilm"), tr("presetText.streetPhotography")]; },
  },
  "builtin:scene:polaroid_pastel": {
    get name() { return tr("presetText.creamyPolaroid"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.liftedBlacksSoftContrastAndPale"); },
    get tags() { return [tr("presetText.instantFilm"), tr("presetText.polaroid"), tr("presetText.cream"), tr("presetText.softHaze")]; },
  },
  "builtin:scene:cinestill_800t": {
    get name() { return tr("presetText.800tCinemaNight"); }, get category() { return tr("presetText.nightAtmosphere"); },
    get description() { return tr("presetText.cinestill800tStyleWithColdBlue"); },
    get tags() { return ["800T", tr("presetText.night"), tr("presetText.cinematic"), tr("presetText.tealAndOrange")]; },
  },
  "builtin:scene:wedding_ceremony_ivory": {
    get name() { return tr("presetText.whiteGownCeremony"); }, get category() { return tr("presetText.bridalAndWedding"); },
    get description() { return tr("presetText.recoverDetailInWhiteGownsAnd"); },
    get tags() { return [tr("presetText.wedding"), tr("presetText.ceremony"), tr("presetText.whiteGown"), tr("presetText.reduceYellow")]; },
  },
  "builtin:scene:wedding_xiuhe_crimson": {
    get name() { return tr("presetText.xiuheVermilion"); }, get category() { return tr("presetText.chineseAesthetics"); },
    get description() { return tr("presetText.refineIntenseRedFabricToVermilion"); },
    get tags() { return [tr("presetText.xiuhe"), tr("presetText.chinese"), tr("presetText.vermilion"), tr("presetText.bridalProcession")]; },
  },
  "builtin:scene:french_manor_oil": {
    get name() { return tr("presetText.frenchEstateOils"); }, get category() { return tr("presetText.vintageOils"); },
    get description() { return tr("presetText.mutedOliveBackgroundsSoftShadowHaze"); },
    get tags() { return [tr("presetText.french"), tr("presetText.oilPainting"), tr("presetText.estate"), tr("presetText.lowKey")]; },
  },
  "builtin:scene:seaside_blue_hour": {
    get name() { return tr("presetText.seasideBlueHour"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.separateTheSeaAndSkyAt"); },
    get tags() { return [tr("presetText.seaside"), tr("presetText.blueTones"), tr("presetText.travel"), tr("presetText.sundown")]; },
  },
  "builtin:scene:snow_crystal_white": {
    get name() { return tr("presetText.crystalSnow"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.compensateForGrayUnderexposedSnowBring"); },
    get tags() { return [tr("presetText.snow"), tr("presetText.winter"), tr("presetText.coolIvory"), tr("presetText.clear")]; },
  },
  "builtin:scene:sakura_pink_dream": {
    get name() { return tr("presetText.softCherryBlossom"); }, get category() { return tr("presetText.freshJapaneseStyle"); },
    get description() { return tr("presetText.pairPalePinkHighlightsWithMuted"); },
    get tags() { return [tr("presetText.cherryBlossom"), tr("presetText.flowerFields"), tr("presetText.softPink"), tr("presetText.spring")]; },
  },
  "builtin:scene:autumn_maillard": {
    get name() { return tr("presetText.autumnCaramel"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.turnYellowGreenFoliageIntoCaramel"); },
    get tags() { return [tr("presetText.toastedBrown"), tr("presetText.caramel"), tr("presetText.autumn"), tr("presetText.ginkgo")]; },
  },
  "builtin:scene:overcast_rescue_clean": {
    get name() { return tr("presetText.rainyDayRecovery"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.restoreContrastAndHealthyColorOn"); },
    get tags() { return [tr("presetText.overcastRescue"), tr("presetText.clear"), tr("presetText.fillLight"), tr("presetText.utility")]; },
  },
  "builtin:scene:city_street_cool": {
    get name() { return tr("presetText.coolCityStreets"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.neutralizeYellowCastsInConcreteAnd"); },
    get tags() { return [tr("presetText.urban"), tr("presetText.streetPhotography"), tr("presetText.coolBlueGray"), tr("presetText.modern")]; },
  },
  "builtin:scene:night_flash_hk": {
    get name() { return tr("presetText.hongKongNightFlash"); }, get category() { return tr("presetText.nightAtmosphere"); },
    get description() { return tr("presetText.aRetroCcdOrFilmFlash"); },
    get tags() { return [tr("presetText.flash"), tr("presetText.hongKong"), tr("presetText.night"), "CCD"]; },
  },
  "builtin:scene:warm_cafe_cozy": {
    get name() { return tr("presetText.warmCaf"); }, get category() { return tr("presetText.indoorAtmosphere"); },
    get description() { return tr("presetText.reduceOrangeCeilingLightKeepWarm"); },
    get tags() { return [tr("presetText.caf"), tr("presetText.indoors"), tr("presetText.outAndAbout"), tr("presetText.warmCaramel")]; },
  },
  "builtin:scene:moody_dark_editorial": {
    get name() { return tr("presetText.lowKeyMood"); }, get category() { return tr("presetText.vintageOils"); },
    get description() { return tr("presetText.deepenBackgroundShadowsAndShapeThe"); },
    get tags() { return [tr("presetText.lowKey"), tr("presetText.mood"), tr("presetText.sideLight"), tr("presetText.sculpted")]; },
  },
  "builtin:scene:dunhuang_golden_mural": {
    get name() { return tr("presetText.goldenDunhuangMural"); }, get category() { return tr("presetText.chineseAesthetics"); },
    get description() { return tr("presetText.mineralBlueAndGreenShadowsMeet"); },
    get tags() { return [tr("presetText.dunhuang"), tr("presetText.mural"), tr("presetText.desert"), tr("presetText.chineseStyle")]; },
  },
  "builtin:scene:soft_silver_bw": {
    get name() { return tr("presetText.softDocumentaryMonochrome"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.lowContrastAndSlightlyLiftedBlacks"); },
    get tags() { return [tr("presetText.blackAndWhite"), tr("presetText.softTones"), tr("presetText.documentary"), tr("presetText.parentAndChild")]; },
  },
  "builtin:combo:korean_white_studio": {
    get name() { return tr("presetText.minimalKoreanStudio"); }, get category() { return tr("presetText.koreanPortraits"); },
    get description() { return tr("presetText.softKoreanGlowAndHighKey"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.korean"), tr("presetText.whiteStudio"), tr("parameterRegistry.dewyGlow")]; },
  },
  "builtin:combo:xiuhe_wedding_grand": {
    get name() { return tr("presetText.traditionalXiuheWedding"); }, get category() { return tr("presetText.bridalAndWedding"); },
    get description() { return tr("presetText.pairXiuheBridalRetouchingWithRich"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.xiuhe"), tr("presetText.chineseWedding")]; },
  },
  "builtin:combo:wedding_ceremony_pure": {
    get name() { return tr("presetText.whiteGownAtTheAltar"); }, get category() { return tr("presetText.bridalAndWedding"); },
    get description() { return tr("presetText.pairCoutureBridalRetouchingWithCeremony"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("editWorkbench.bridal2"), tr("presetText.ceremony")]; },
  },
  "builtin:combo:hk_night_flash_suite": {
    get name() { return tr("presetText.hongKongFlashPortrait"); }, get category() { return tr("presetText.nightAtmosphere"); },
    get description() { return tr("presetText.combineDefinedContoursWithNightFlash"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.hongKong"), tr("presetText.flash"), tr("presetText.night")]; },
  },
  "builtin:combo:wong_kar_wai_hk": {
    get name() { return tr("presetText.wongKarWaiVintage"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.combineHongKongContoursWithTeal"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.hongKong"), tr("presetText.wongKarWai"), tr("presetText.cinematic")]; },
  },
  "builtin:combo:fuji_nc_street_portrait": {
    get name() { return tr("presetText.fujiNcStreetPortrait"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.combineUntouchedFaceShapesWithFuji"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.fujiNc"), tr("presetText.streetPortrait"), tr("editWorkbench.film")]; },
  },
  "builtin:combo:kodak_portra_editorial": {
    get name() { return tr("presetText.kodakPortraEditorial"); }, get category() { return tr("presetText.vintageFilm"); },
    get description() { return tr("presetText.combineStudioDodgeAndBurnWith"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.kodak"), "Portra", tr("presetText.editorial")]; },
  },
  "builtin:combo:seaside_blue_editorial": {
    get name() { return tr("presetText.blueHourPortrait"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.pairDewySkinWithBlueHour"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.seaside"), tr("presetText.blueTones"), tr("presetText.travel")]; },
  },
  "builtin:combo:snow_winter_fairy": {
    get name() { return tr("presetText.winterClarity"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.pairLuminousSkinWithCrystalSnow"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.snow"), tr("presetText.cool"), tr("presetText.winter")]; },
  },
  "builtin:combo:sakura_spring_girl": {
    get name() { return tr("presetText.springBlossomPortrait"); }, get category() { return tr("presetText.freshJapaneseStyle"); },
    get description() { return tr("presetText.pairSoftKoreanGlowWithCherry"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.cherryBlossom"), tr("presetText.flowerFields"), tr("presetText.spring")]; },
  },
  "builtin:combo:autumn_maillard_film": {
    get name() { return tr("presetText.vintageAutumnWarmth"); }, get category() { return tr("presetText.outdoorLight"); },
    get description() { return tr("presetText.pairNaturalWarmthWithCaramelFoliage"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.toastedBrown"), tr("presetText.autumn"), tr("presetText.caramel")]; },
  },
  "builtin:combo:french_oil_gown": {
    get name() { return tr("presetText.frenchEstateCouture"); }, get category() { return tr("presetText.vintageOils"); },
    get description() { return tr("presetText.pairFullLengthGownRetouchingWith"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.french"), tr("presetText.oilPainting"), tr("presetText.formalwear")]; },
  },
  "builtin:combo:dunhuang_guofeng_epic": {
    get name() { return tr("presetText.dunhuangSplendor"); }, get category() { return tr("presetText.chineseAesthetics"); },
    get description() { return tr("presetText.pairXiuheBridalRetouchingWithThe"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.dunhuang"), tr("presetText.chineseStyle"), tr("presetText.classical")]; },
  },
  "builtin:combo:ceo_business_portrait": {
    get name() { return tr("presetText.executiveHeadshot"); }, get category() { return tr("presetText.idAndHeadshots"); },
    get description() { return tr("presetText.pairAnExecutivePortraitWithStudio"); },
    get tags() { return [tr("presetText.oneClickCombination"), tr("presetText.business"), tr("presetText.executive"), tr("presetText.headshot")]; },
  },
};

export function presetText(preset: PresetV2): PresetText {
  return preset.builtin && Object.hasOwn(builtins, preset.id) ? builtins[preset.id] : preset;
}

export function slotName(slot: ActivePresetSlot) {
  return builtins[slot.presetId]?.name ?? slot.name;
}
