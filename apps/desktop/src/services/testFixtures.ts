import type { PresetConfig, WorkbenchRecipe } from "../types/api";
import { fromPreset } from "./recipes";

const testPreset: PresetConfig = {
  name: "test",
  display_name: "Test",
  description: "Test defaults",
  strengths: {
    skin_smoothing: 0.2,
    neutral_gray: 0,
    skin_whitening: 0,
    skin_tone_unify: 0,
    body_skin_tone: 0,
    blemish_removal: 0.4,
    shine_removal: 0,
    eye_bag_removal: 0,
    nasolabial_fold: 0,
    fine_wrinkle_removal: 0,
    smile_line_sculpt: 0,
    under_eye_cleanup: 0.2,
    dodge_burn: 0.2,
    warmth_shift: 0.1,
    highlight_recovery: 0.3,
    shadow_lift: 0.2,
    preserve_texture: 0.9,
    eye_white: 0,
    teeth_whitening: 0,
    lip_color: 0,
    eyebrow_detail: 0,
    eye_size: 0,
    nose_width: 0,
    mouth_width: 0,
    jaw_slim: 0,
    body_skin_smoothing: 0,
    body_skin_evenness: 0,
    underarm_cleanup: 0,
    clothing_dewrinkle: 0,
    head_scale: 0,
    shoulder_width: 0,
    waist_slim: 0,
    arm_slim: 0,
    hip_width: 0,
    leg_slim: 0,
    leg_length: 0,
    allow_liquify: false,
    allow_face_reshape: false,
    allow_body_reshape: false,
  },
  child_safe: true,
  export_format: "jpg",
  export_bit_depth: 8,
  tiff_compression: "none",
  export_quality: 95,
  create_psd: true,
  create_proof: true,
  recommended_compute: "local",
};

export function makeRecipe(exposure = 0): WorkbenchRecipe {
  const recipe = fromPreset(testPreset);
  recipe.adjustments.color.exposure = exposure;
  return recipe;
}
