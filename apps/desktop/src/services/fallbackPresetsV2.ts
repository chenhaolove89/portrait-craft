import type { PresetV2 } from "../types/api";

/** Offline fallback mirror of backend built-in Preset v2 matrix (10 portrait + 15 scene + 6 combo). */
export const FALLBACK_PRESETS_V2: PresetV2[] = [
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:natural_raw",
    "kind": "portrait",
    "name": "原生质感",
    "category": "真实自然",
    "tags": [
      "原生",
      "纪实",
      "零美型"
    ],
    "description": "极轻瑕疵清理与眼周倦容淡化，96% 完整保留原生毛孔与骨相，零美型，适合纪实与街拍。",
    "builtin": true,
    "favorite": false,
    "swatch": "natural_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.16,
        "neutral_gray": 0.2,
        "skin_whitening": 0.14,
        "skin_tone_unify": 0.24,
        "blemish_removal": 0.46,
        "shine_removal": 0.26,
        "eye_bag_removal": 0.22,
        "nasolabial_fold": 0.16,
        "fine_wrinkle_removal": 0.2,
        "smile_line_sculpt": 0.14,
        "under_eye_cleanup": 0.2,
        "dodge_burn": 0.2,
        "warmth_shift": 0.04,
        "highlight_recovery": 0.26,
        "shadow_lift": 0.18,
        "preserve_texture": 0.96,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.14
          },
          "outer_flyaway_removal": {
            "enabled": false,
            "strength": 0.0
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight_style": "natural"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:family_warm",
    "kind": "portrait",
    "name": "自然居家",
    "category": "真实自然",
    "tags": [
      "家庭",
      "亲子",
      "日常"
    ],
    "description": "柔和提亮面部暗沉并保留真实肤质与笑意，适合家庭纪实、日常旅拍与多人合影。",
    "builtin": true,
    "favorite": false,
    "swatch": "natural_family",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.22,
        "neutral_gray": 0.2,
        "skin_whitening": 0.14,
        "skin_tone_unify": 0.24,
        "blemish_removal": 0.45,
        "shine_removal": 0.24,
        "eye_bag_removal": 0.2,
        "nasolabial_fold": 0.14,
        "fine_wrinkle_removal": 0.18,
        "smile_line_sculpt": 0.12,
        "under_eye_cleanup": 0.22,
        "dodge_burn": 0.2,
        "warmth_shift": 0.08,
        "highlight_recovery": 0.28,
        "shadow_lift": 0.22,
        "preserve_texture": 0.92,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.16
          },
          "outer_flyaway_removal": {
            "enabled": false,
            "strength": 0.0
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight_style": "natural"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:child_safe",
    "kind": "portrait",
    "name": "幼童柔护",
    "category": "护童专属",
    "tags": [
      "儿童",
      "护童锁",
      "自然"
    ],
    "description": "强制护童锁：禁用一切美型与液化，严格限制磨皮与美白上限，守护幼童天然肌理与纯真神态。",
    "builtin": true,
    "favorite": false,
    "swatch": "child_safe",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail"
    ],
    "default_strength": 1.0,
    "child_safe": true,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 0.85,
        "male": 0.75,
        "child": 1.0,
        "senior": 0.7
      },
      "role_overrides": {
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.08,
        "neutral_gray": 0.06,
        "skin_whitening": 0.05,
        "skin_tone_unify": 0.1,
        "blemish_removal": 0.15,
        "under_eye_cleanup": 0.08,
        "dodge_burn": 0.1,
        "warmth_shift": 0.04,
        "highlight_recovery": 0.24,
        "shadow_lift": 0.18,
        "preserve_texture": 0.96,
        "allow_liquify": false,
        "allow_face_reshape": false,
        "allow_body_reshape": false
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.1
          },
          "outer_flyaway_removal": {
            "enabled": false,
            "strength": 0.0
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight_style": "natural"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:studio_editorial",
    "kind": "portrait",
    "name": "影棚高定",
    "category": "影棚商业",
    "tags": [
      "棚拍",
      "中性灰",
      "肖像"
    ],
    "description": "商业棚拍标准精修：高保真中性灰匀肤、镜片与油光清理、自然收颌与立体骨相塑造。",
    "builtin": true,
    "favorite": false,
    "swatch": "studio_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.face_reshape"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.16,
        "neutral_gray": 0.38,
        "skin_whitening": 0.42,
        "skin_tone_unify": 0.56,
        "blemish_removal": 0.44,
        "shine_removal": 0.46,
        "eyeglass_glare_removal": 0.25,
        "eye_bag_removal": 0.42,
        "nasolabial_fold": 0.32,
        "fine_wrinkle_removal": 0.36,
        "smile_line_sculpt": 0.24,
        "neck_wrinkle_removal": 0.22,
        "under_eye_cleanup": 0.3,
        "dodge_burn": 0.34,
        "warmth_shift": 0.04,
        "highlight_recovery": 0.26,
        "shadow_lift": 0.22,
        "preserve_texture": 0.97,
        "hair_shine": 0.16,
        "jaw_slim": 0.16,
        "smooth_face_contour": 0.24,
        "allow_face_reshape": true,
        "allow_liquify": false,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.16
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.4
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight_style": "natural"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:commercial_glamour",
    "kind": "portrait",
    "name": "商业旗舰",
    "category": "影棚商业",
    "tags": [
      "商业",
      "旗舰",
      "杂志",
      "全身"
    ],
    "description": "旗舰级杂志成片精修：全身肤色统一、中性灰磨皮、精致妆容立体度与柔和鹅蛋脸型塑形。",
    "builtin": true,
    "favorite": false,
    "swatch": "commercial_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.makeup",
      "portrait.face_reshape",
      "portrait.clothing"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.36,
        "neutral_gray": 0.46,
        "skin_whitening": 0.48,
        "skin_tone_unify": 0.66,
        "body_skin_tone": 0.84,
        "body_skin_smoothing": 0.32,
        "body_skin_evenness": 0.44,
        "underarm_cleanup": 0.5,
        "clothing_dewrinkle": 0.34,
        "blemish_removal": 0.6,
        "shine_removal": 0.68,
        "eyeglass_glare_removal": 0.4,
        "eye_bag_removal": 0.56,
        "nasolabial_fold": 0.4,
        "fine_wrinkle_removal": 0.48,
        "smile_line_sculpt": 0.32,
        "double_chin_removal": 0.26,
        "neck_wrinkle_removal": 0.36,
        "under_eye_cleanup": 0.28,
        "dodge_burn": 0.32,
        "warmth_shift": 0.04,
        "highlight_recovery": 0.18,
        "shadow_lift": 0.22,
        "preserve_texture": 0.93,
        "eye_white": 0.36,
        "eyebrow_detail": 0.16,
        "lip_color": 0.32,
        "blush": 0.18,
        "blush_shade": "peach",
        "aegyo_sal": 0.18,
        "contour": 0.22,
        "eye_size": 0.16,
        "jaw_slim": 0.32,
        "cheekbone_slim": 0.2,
        "smooth_face_contour": 0.52,
        "smile_lift": 0.26,
        "hair_part_fill": 0.28,
        "hair_shine": 0.2,
        "hair_volume": 0.14,
        "allow_face_reshape": true,
        "allow_liquify": false,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.18
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.58
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": true,
            "strength": 0.44
          },
          "catchlight_style": "octabox"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:porcelain_glow",
    "kind": "portrait",
    "name": "清透白皙",
    "category": "韩系写真",
    "tags": [
      "冷白",
      "水光",
      "韩系",
      "写真"
    ],
    "description": "冷白水光清透肌理：柔嫩匀净肤色、蜜桃气色妆感与微水光提亮，适合室内写真与韩系形象照。",
    "builtin": true,
    "favorite": false,
    "swatch": "korean_studio",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.makeup"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.32,
        "neutral_gray": 0.38,
        "skin_whitening": 0.46,
        "skin_tone_unify": 0.54,
        "body_skin_tone": 0.52,
        "blemish_removal": 0.58,
        "shine_removal": 0.44,
        "eye_bag_removal": 0.46,
        "nasolabial_fold": 0.32,
        "fine_wrinkle_removal": 0.36,
        "smile_line_sculpt": 0.24,
        "under_eye_cleanup": 0.3,
        "dodge_burn": 0.26,
        "warmth_shift": -0.02,
        "highlight_recovery": 0.22,
        "shadow_lift": 0.28,
        "preserve_texture": 0.94,
        "eye_white": 0.28,
        "lip_color": 0.28,
        "lipstick_shade": "peach",
        "blush": 0.16,
        "blush_shade": "peach",
        "aegyo_sal": 0.16,
        "dewy_skin_highlight": 0.18,
        "hair_shine": 0.18,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.16
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.38
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": true,
            "strength": 0.26
          },
          "catchlight_style": "window"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:bridal_radiance",
    "kind": "portrait",
    "name": "新娘高定",
    "category": "婚纱婚礼",
    "tags": [
      "婚纱",
      "新娘",
      "全身",
      "礼服"
    ],
    "description": "婚纱礼服专属精修：强化颈肩手部与全身肤色无痕衔接、祛腋下暗沉与礼服褶皱，妆容洁净高贵。",
    "builtin": true,
    "favorite": false,
    "swatch": "bridal_luminous",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.makeup",
      "portrait.clothing"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.3,
        "neutral_gray": 0.42,
        "skin_whitening": 0.42,
        "skin_tone_unify": 0.58,
        "body_skin_tone": 0.72,
        "body_skin_smoothing": 0.28,
        "body_skin_evenness": 0.42,
        "hand_beautify": 0.32,
        "underarm_cleanup": 0.44,
        "clothing_dewrinkle": 0.32,
        "clothing_lint_removal": 0.24,
        "blemish_removal": 0.58,
        "shine_removal": 0.52,
        "eye_bag_removal": 0.44,
        "nasolabial_fold": 0.34,
        "fine_wrinkle_removal": 0.4,
        "smile_line_sculpt": 0.26,
        "neck_wrinkle_removal": 0.3,
        "under_eye_cleanup": 0.28,
        "dodge_burn": 0.34,
        "warmth_shift": 0.02,
        "highlight_recovery": 0.32,
        "shadow_lift": 0.26,
        "preserve_texture": 0.95,
        "eye_white": 0.3,
        "lip_color": 0.24,
        "blush": 0.14,
        "blush_shade": "rose",
        "dewy_skin_highlight": 0.14,
        "hair_shine": 0.18,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.18
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.44
          },
          "teeth_whitening": {
            "enabled": true,
            "strength": 0.2
          },
          "catchlight": {
            "enabled": true,
            "strength": 0.28
          },
          "catchlight_style": "natural"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:male_sculpt",
    "kind": "portrait",
    "name": "男士质感",
    "category": "男士专属",
    "tags": [
      "男士",
      "商务",
      "零女妆",
      "硬朗"
    ],
    "description": "硬朗克制男像方案：完整保留原生胡茬与阳刚肤质纹理，重点控油、淡化眼袋并强化五官立体感，零女妆。",
    "builtin": true,
    "favorite": false,
    "swatch": "studio_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.clothing"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 0.85,
        "male": 1.0,
        "child": 0.35,
        "senior": 0.75
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.1,
        "neutral_gray": 0.26,
        "skin_whitening": 0.06,
        "skin_tone_unify": 0.3,
        "blemish_removal": 0.44,
        "shine_removal": 0.56,
        "eyeglass_glare_removal": 0.35,
        "eye_bag_removal": 0.36,
        "nasolabial_fold": 0.18,
        "fine_wrinkle_removal": 0.14,
        "double_chin_removal": 0.2,
        "under_eye_cleanup": 0.22,
        "dodge_burn": 0.42,
        "warmth_shift": 0.04,
        "highlight_recovery": 0.28,
        "shadow_lift": 0.18,
        "preserve_texture": 0.98,
        "eyebrow_detail": 0.22,
        "clothing_dewrinkle": 0.36,
        "clothing_lint_removal": 0.34,
        "allow_face_reshape": false,
        "allow_liquify": false,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.12
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.24
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight_style": "natural"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:senior_grace",
    "kind": "portrait",
    "name": "长辈自然",
    "category": "真实自然",
    "tags": [
      "长辈",
      "全家福",
      "自然"
    ],
    "description": "尊重岁月质感：仅温和提气色、柔化硬阴影、淡化眼袋浮肿与衣领浮尘，绝不把皱纹磨成塑料脸。",
    "builtin": true,
    "favorite": false,
    "swatch": "natural_family",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.12,
        "neutral_gray": 0.18,
        "skin_whitening": 0.1,
        "skin_tone_unify": 0.26,
        "blemish_removal": 0.3,
        "shine_removal": 0.32,
        "eye_bag_removal": 0.28,
        "nasolabial_fold": 0.12,
        "fine_wrinkle_removal": 0.12,
        "under_eye_cleanup": 0.24,
        "dodge_burn": 0.16,
        "warmth_shift": 0.08,
        "highlight_recovery": 0.28,
        "shadow_lift": 0.24,
        "preserve_texture": 0.96,
        "lip_color": 0.12,
        "allow_face_reshape": false,
        "allow_liquify": false,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.12
          },
          "outer_flyaway_removal": {
            "enabled": false,
            "strength": 0.0
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight_style": "natural"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:portrait:id_clean",
    "kind": "portrait",
    "name": "证件精修",
    "category": "证件形象",
    "tags": [
      "证件照",
      "形象照",
      "对称矫正"
    ],
    "description": "标准证件与职业形象照：净澈碎发、温和去眼镜反光、微调高低眉/大小眼/歪头矫正，严守真实个人辨识度。",
    "builtin": true,
    "favorite": false,
    "swatch": "cool_glow_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.face_reshape",
      "portrait.clothing"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": null,
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.22,
        "neutral_gray": 0.32,
        "skin_whitening": 0.26,
        "skin_tone_unify": 0.42,
        "blemish_removal": 0.56,
        "shine_removal": 0.52,
        "eyeglass_glare_removal": 0.55,
        "eye_bag_removal": 0.4,
        "nasolabial_fold": 0.24,
        "fine_wrinkle_removal": 0.26,
        "neck_wrinkle_removal": 0.22,
        "under_eye_cleanup": 0.28,
        "dodge_burn": 0.24,
        "warmth_shift": 0.0,
        "highlight_recovery": 0.26,
        "shadow_lift": 0.24,
        "preserve_texture": 0.95,
        "eye_white": 0.22,
        "lip_color": 0.18,
        "eye_symmetry": 0.32,
        "brow_symmetry": 0.32,
        "head_tilt_correct": 0.38,
        "clothing_dewrinkle": 0.32,
        "clothing_lint_removal": 0.3,
        "allow_face_reshape": true,
        "allow_liquify": false,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.24
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.52
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": true,
            "strength": 0.18
          },
          "catchlight_style": "natural"
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:neutral_base",
    "kind": "scene",
    "name": "标准直出",
    "category": "基础中性",
    "tags": [
      "中性",
      "直出",
      "复位"
    ],
    "description": "零偏色中性基准：快速复位场景与色彩参数，保留相机原片光影色彩。",
    "builtin": true,
    "favorite": false,
    "swatch": "natural_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.regions",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.0,
          "contrast": 0.0,
          "saturation": 0.0
        },
        "detail": {
          "clarity": 0.0,
          "sharpening": 0.04,
          "noise_reduction": 0.0,
          "grain": 0.0
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:studio_grey",
    "kind": "scene",
    "name": "影棚高级灰",
    "category": "影棚棚拍",
    "tags": [
      "棚拍",
      "高级灰",
      "商业"
    ],
    "description": "洁净棚拍高级灰氛围：主动清理背景杂尘、柔光压稳高光并提升主体立体分离度。",
    "builtin": true,
    "favorite": false,
    "swatch": "studio_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.regions",
      "scene.lighting_backdrop",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "subject": {
          "exposure": 0.08,
          "contrast": -0.04,
          "highlights": -0.1,
          "shadows": 0.18,
          "temperature": 0.02,
          "tint": 0.02,
          "vibrance": 0.1
        },
        "background": {
          "exposure": -0.08,
          "contrast": 0.05,
          "highlights": -0.2,
          "blacks": -0.03,
          "vibrance": 0.06
        },
        "backdrop": {
          "cleanup_strength": 0.35
        },
        "relight": {
          "preset": "soft_fill",
          "strength": 24.0,
          "warmth": 6.0,
          "shadow_lift": 20.0,
          "preserve_background": 92.0
        },
        "detail": {
          "sharpening": 0.1,
          "noise_reduction": 0.06,
          "clarity": -0.03
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:high_key_pure",
    "kind": "scene",
    "name": "纯白高调",
    "category": "影棚棚拍",
    "tags": [
      "高调",
      "婚纱",
      "纯白"
    ],
    "description": "明亮洁净高调白纱光感：温和压回高光细节、提亮暗部与背景明度，适合婚纱棚拍与清新形象照。",
    "builtin": true,
    "favorite": false,
    "swatch": "bridal_luminous",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.regions",
      "scene.lighting_backdrop",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.1,
          "contrast": -0.06,
          "highlights": -0.22,
          "shadows": 0.22,
          "whites": 0.08,
          "temperature": -0.02,
          "tint": 0.02,
          "vibrance": 0.06
        },
        "subject": {
          "exposure": 0.05,
          "shadows": 0.14,
          "highlights": -0.12
        },
        "background": {
          "highlights": -0.16,
          "hsl": {
            "yellow": {
              "hue": 6,
              "saturation": -0.14,
              "lightness": 0.06,
              "saturation_limit": 0.75
            },
            "green": {
              "hue": 10,
              "saturation": -0.16,
              "lightness": 0.04,
              "saturation_limit": 0.75
            }
          }
        },
        "relight": {
          "preset": "soft_fill",
          "strength": 18.0,
          "warmth": 4.0,
          "shadow_lift": 18.0,
          "preserve_background": 94.0
        },
        "detail": {
          "sharpening": 0.08,
          "noise_reduction": 0.05,
          "clarity": -0.03
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:golden_backlit",
    "kind": "scene",
    "name": "暖阳逆光",
    "category": "外景光影",
    "tags": [
      "逆光",
      "夕阳",
      "暖金"
    ],
    "description": "夕阳逆光氛围：大幅拉回天空高光、柔和补亮逆光面部暗部，融入暖金夕阳轮廓光效。",
    "builtin": true,
    "favorite": false,
    "swatch": "backlit_warm",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.lighting_backdrop",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.06,
          "contrast": -0.04,
          "highlights": -0.32,
          "shadows": 0.3,
          "temperature": 0.12,
          "tint": 0.02,
          "vibrance": 0.1
        },
        "color_grading": {
          "shadows": {
            "hue": 32.0,
            "saturation": 8.0,
            "luminance": 2.0
          },
          "highlights": {
            "hue": 42.0,
            "saturation": 16.0,
            "luminance": 4.0
          },
          "blending": 66.0
        },
        "relight": {
          "preset": "warm_sunset",
          "strength": 24.0,
          "warmth": 22.0,
          "shadow_lift": 24.0,
          "preserve_background": 88.0
        },
        "detail": {
          "clarity": -0.04,
          "sharpening": 0.07,
          "noise_reduction": 0.04
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:japanese_airy",
    "kind": "scene",
    "name": "日系清透",
    "category": "清新日系",
    "tags": [
      "日系",
      "清新",
      "空气感",
      "蓝调"
    ],
    "description": "日系空气感：高明度低反差通透影调、青蓝暗部微染与轻柔颗粒，适合海边、校园与日常小清新。",
    "builtin": true,
    "favorite": false,
    "swatch": "japanese_airy",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.16,
          "contrast": -0.14,
          "highlights": -0.18,
          "shadows": 0.28,
          "blacks": 0.1,
          "temperature": -0.05,
          "tint": 0.01,
          "vibrance": 0.06,
          "saturation": -0.08,
          "hsl": {
            "aqua": {
              "hue": -6,
              "saturation": 0.12,
              "lightness": 0.08,
              "saturation_limit": 0.72
            },
            "blue": {
              "hue": -8,
              "saturation": 0.08,
              "lightness": 0.1,
              "saturation_limit": 0.72
            },
            "green": {
              "hue": 12,
              "saturation": -0.14,
              "lightness": 0.06,
              "saturation_limit": 0.7
            }
          }
        },
        "color_grading": {
          "shadows": {
            "hue": 205.0,
            "saturation": 12.0,
            "luminance": 6.0
          },
          "highlights": {
            "hue": 44.0,
            "saturation": 6.0,
            "luminance": 2.0
          },
          "blending": 68.0
        },
        "detail": {
          "clarity": -0.08,
          "sharpening": 0.06,
          "noise_reduction": 0.04,
          "grain": 0.08
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:fuji_classic_chrome",
    "kind": "scene",
    "name": "富士青绿",
    "category": "胶片复古",
    "tags": [
      "富士",
      "胶片",
      "青绿",
      "扫街"
    ],
    "description": "富士 Classic Chrome 胶片风：压低草绿与高饱和杂色，赋予阴影冷冽青绿层次与通透胶片质感。",
    "builtin": true,
    "favorite": false,
    "swatch": "forest_fresh",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.02,
          "contrast": 0.1,
          "highlights": -0.22,
          "shadows": 0.14,
          "blacks": 0.06,
          "temperature": -0.03,
          "tint": -0.02,
          "vibrance": 0.04,
          "saturation": -0.12,
          "curve": [
            0.03,
            0.24,
            0.5,
            0.76,
            0.96
          ],
          "hsl": {
            "yellow": {
              "hue": 10,
              "saturation": -0.18,
              "lightness": -0.04,
              "saturation_limit": 0.76
            },
            "green": {
              "hue": 18,
              "saturation": -0.26,
              "lightness": -0.08,
              "saturation_limit": 0.74
            },
            "blue": {
              "hue": -10,
              "saturation": -0.16,
              "lightness": -0.05,
              "saturation_limit": 0.76
            }
          }
        },
        "color_grading": {
          "shadows": {
            "hue": 186.0,
            "saturation": 14.0,
            "luminance": -2.0
          },
          "highlights": {
            "hue": 48.0,
            "saturation": 7.0,
            "luminance": 1.0
          },
          "blending": 62.0
        },
        "detail": {
          "clarity": 0.04,
          "sharpening": 0.08,
          "grain": 0.14
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:kodak_portra_warm",
    "kind": "scene",
    "name": "柯达暖金",
    "category": "胶片复古",
    "tags": [
      "柯达",
      "Portra",
      "胶片",
      "暖调"
    ],
    "description": "经典 Portra 400 胶片人像色：暖金肤色层次、微抬黑位胶片灰与细腻有机银盐颗粒。",
    "builtin": true,
    "favorite": false,
    "swatch": "film_editorial",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.04,
          "contrast": 0.06,
          "highlights": -0.18,
          "shadows": 0.14,
          "blacks": 0.12,
          "temperature": 0.09,
          "tint": 0.03,
          "vibrance": 0.08,
          "saturation": -0.06,
          "curve": [
            0.04,
            0.25,
            0.51,
            0.76,
            0.97
          ]
        },
        "color_grading": {
          "shadows": {
            "hue": 192.0,
            "saturation": 10.0,
            "luminance": 3.0
          },
          "midtones": {
            "hue": 36.0,
            "saturation": 8.0,
            "luminance": 0.0
          },
          "highlights": {
            "hue": 44.0,
            "saturation": 14.0,
            "luminance": 2.0
          },
          "blending": 65.0
        },
        "vignette_amount": -14.0,
        "detail": {
          "clarity": 0.04,
          "sharpening": 0.08,
          "grain": 0.15
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:forest_wedding",
    "kind": "scene",
    "name": "婚礼森系",
    "category": "外景光影",
    "tags": [
      "森系",
      "草坪",
      "婚礼",
      "外景"
    ],
    "description": "户外草坪与林间人像专用：将刺眼黄绿植被压为高级青墨绿，同时独立保持人物肤色暖净通透。",
    "builtin": true,
    "favorite": false,
    "swatch": "forest_fresh",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.hsl_grading",
      "scene.regions",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "subject": {
          "exposure": 0.08,
          "shadows": 0.16,
          "temperature": 0.04,
          "tint": 0.05,
          "vibrance": 0.06
        },
        "background": {
          "exposure": -0.06,
          "contrast": 0.06,
          "hsl": {
            "yellow": {
              "hue": 18,
              "saturation": -0.24,
              "lightness": -0.08,
              "saturation_limit": 0.75
            },
            "green": {
              "hue": 22,
              "saturation": -0.22,
              "lightness": -0.12,
              "saturation_limit": 0.75
            }
          }
        },
        "color_grading": {
          "shadows": {
            "hue": 168.0,
            "saturation": 10.0,
            "luminance": -2.0
          },
          "highlights": {
            "hue": 46.0,
            "saturation": 8.0,
            "luminance": 2.0
          },
          "blending": 60.0
        },
        "vignette_amount": -10.0,
        "detail": {
          "sharpening": 0.09,
          "noise_reduction": 0.04
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:creamy_french",
    "kind": "scene",
    "name": "奶油法式",
    "category": "韩系奶油",
    "tags": [
      "奶油",
      "法式",
      "韩系",
      "室内"
    ],
    "description": "柔雾低反差奶油质感：温和杏米暖调、柔焦细腻高光与干净浅色背景净化，适合韩系与法式室内写真。",
    "builtin": true,
    "favorite": false,
    "swatch": "korean_studio",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.lighting_backdrop",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.1,
          "contrast": -0.08,
          "highlights": -0.12,
          "shadows": 0.22,
          "blacks": 0.05,
          "temperature": 0.04,
          "tint": 0.03,
          "vibrance": 0.04,
          "saturation": -0.05
        },
        "color_grading": {
          "shadows": {
            "hue": 34.0,
            "saturation": 7.0,
            "luminance": 4.0
          },
          "highlights": {
            "hue": 28.0,
            "saturation": 6.0,
            "luminance": 2.0
          },
          "blending": 62.0
        },
        "backdrop": {
          "cleanup_strength": 0.28
        },
        "detail": {
          "sharpening": 0.06,
          "noise_reduction": 0.06,
          "clarity": -0.06
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:retro_hk_film",
    "kind": "scene",
    "name": "复古港风",
    "category": "胶片复古",
    "tags": [
      "港风",
      "复古",
      "电影",
      "情绪"
    ],
    "description": "90 年代王家卫式港风电影色：青绿电影暗调与琥珀暖高光撞色、明艳红调、迷人暗角与颗粒。",
    "builtin": true,
    "favorite": false,
    "swatch": "vintage_hk",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": -0.02,
          "contrast": 0.12,
          "highlights": -0.2,
          "shadows": 0.12,
          "blacks": 0.08,
          "temperature": 0.08,
          "tint": -0.03,
          "vibrance": 0.1,
          "saturation": -0.04,
          "hsl": {
            "red": {
              "hue": -4,
              "saturation": 0.16,
              "lightness": -0.04,
              "saturation_limit": 0.82
            },
            "green": {
              "hue": 16,
              "saturation": 0.08,
              "lightness": -0.08,
              "saturation_limit": 0.72
            },
            "aqua": {
              "hue": -10,
              "saturation": 0.14,
              "lightness": -0.06,
              "saturation_limit": 0.72
            }
          }
        },
        "color_grading": {
          "shadows": {
            "hue": 162.0,
            "saturation": 20.0,
            "luminance": -3.0
          },
          "midtones": {
            "hue": 40.0,
            "saturation": 8.0,
            "luminance": 0.0
          },
          "highlights": {
            "hue": 38.0,
            "saturation": 16.0,
            "luminance": 2.0
          },
          "blending": 58.0
        },
        "vignette_amount": -22.0,
        "detail": {
          "clarity": -0.04,
          "sharpening": 0.07,
          "noise_reduction": 0.06,
          "grain": 0.18
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:cool_editorial",
    "kind": "scene",
    "name": "清冷氛围",
    "category": "影棚棚拍",
    "tags": [
      "清冷",
      "冷白",
      "时尚",
      "蓝调"
    ],
    "description": "冷白高阶时尚感：收净背景冷青蓝层次、提亮面部暗影，清透不发灰，适合杂志与清冷人像。",
    "builtin": true,
    "favorite": false,
    "swatch": "cool_glow_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.regions",
      "scene.hsl_grading",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "subject": {
          "exposure": 0.05,
          "shadows": 0.16,
          "highlights": -0.08
        },
        "background": {
          "exposure": -0.04,
          "hsl": {
            "aqua": {
              "hue": 8,
              "saturation": -0.08,
              "lightness": 0.0,
              "saturation_limit": 0.66
            },
            "blue": {
              "hue": 5,
              "saturation": -0.04,
              "lightness": -0.02,
              "saturation_limit": 0.66
            }
          }
        },
        "color_grading": {
          "shadows": {
            "hue": 216.0,
            "saturation": 10.0,
            "luminance": -1.0
          },
          "blending": 60.0
        },
        "detail": {
          "sharpening": 0.08,
          "noise_reduction": 0.04
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:night_neon",
    "kind": "scene",
    "name": "夜景霓虹",
    "category": "夜景氛围",
    "tags": [
      "夜景",
      "霓虹",
      "街拍",
      "降噪"
    ],
    "description": "城市夜景专用：主动高感降噪 + 柔光补亮主体面部，稳压街灯高光并强化霓虹青蓝暖金冷暖分离。",
    "builtin": true,
    "favorite": false,
    "swatch": "night_neon_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.hsl_grading",
      "scene.regions",
      "scene.lighting_backdrop",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "subject": {
          "exposure": 0.14,
          "highlights": -0.16,
          "shadows": 0.26,
          "temperature": 0.04,
          "tint": 0.03,
          "vibrance": 0.08
        },
        "background": {
          "exposure": -0.06,
          "contrast": 0.12,
          "highlights": -0.28,
          "blacks": -0.06,
          "vibrance": 0.18,
          "hsl": {
            "blue": {
              "hue": -10,
              "saturation": 0.18,
              "lightness": -0.06,
              "saturation_limit": 0.8
            },
            "aqua": {
              "hue": -6,
              "saturation": 0.16,
              "lightness": 0.0,
              "saturation_limit": 0.8
            }
          }
        },
        "color_grading": {
          "shadows": {
            "hue": 212.0,
            "saturation": 16.0,
            "luminance": -4.0
          },
          "highlights": {
            "hue": 32.0,
            "saturation": 10.0,
            "luminance": 0.0
          },
          "blending": 54.0
        },
        "relight": {
          "preset": "soft_fill",
          "strength": 30.0,
          "warmth": 10.0,
          "shadow_lift": 28.0,
          "preserve_background": 92.0
        },
        "vignette_amount": -16.0,
        "detail": {
          "sharpening": 0.09,
          "noise_reduction": 0.22
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:oriental_ink",
    "kind": "scene",
    "name": "中式古风",
    "category": "国风美学",
    "tags": [
      "古风",
      "汉服",
      "青黛",
      "国风"
    ],
    "description": "青黛水墨意境：克制全局饱和度、柔化锐利高光、青黛暗调搭配温润玉色肌肤光感，适合汉服与新中式。",
    "builtin": true,
    "favorite": false,
    "swatch": "cool_glow_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.02,
          "contrast": -0.04,
          "highlights": -0.18,
          "shadows": 0.16,
          "blacks": 0.06,
          "temperature": -0.02,
          "tint": 0.01,
          "vibrance": -0.06,
          "saturation": -0.16,
          "curve": [
            0.03,
            0.25,
            0.5,
            0.75,
            0.96
          ],
          "hsl": {
            "red": {
              "hue": -4,
              "saturation": 0.1,
              "lightness": -0.02,
              "saturation_limit": 0.78
            },
            "green": {
              "hue": 16,
              "saturation": -0.24,
              "lightness": -0.1,
              "saturation_limit": 0.72
            },
            "blue": {
              "hue": -12,
              "saturation": -0.18,
              "lightness": -0.08,
              "saturation_limit": 0.72
            }
          }
        },
        "color_grading": {
          "shadows": {
            "hue": 196.0,
            "saturation": 12.0,
            "luminance": -2.0
          },
          "highlights": {
            "hue": 42.0,
            "saturation": 8.0,
            "luminance": 2.0
          },
          "blending": 68.0
        },
        "vignette_amount": -12.0,
        "detail": {
          "clarity": -0.08,
          "sharpening": 0.05,
          "grain": 0.06
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:monochrome_film",
    "kind": "scene",
    "name": "情绪黑白",
    "category": "胶片复古",
    "tags": [
      "黑白",
      "情绪",
      "银盐",
      "纪实"
    ],
    "description": "高级银盐黑白：雕塑级灰阶层次、强光影反差与细腻胶片颗粒，聚焦人物神态与情绪张力。",
    "builtin": true,
    "favorite": false,
    "swatch": "monochrome_editorial",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.04,
          "contrast": 0.18,
          "highlights": -0.1,
          "shadows": 0.14,
          "whites": 0.08,
          "blacks": -0.06,
          "saturation": -1.0,
          "curve": [
            0.02,
            0.22,
            0.51,
            0.78,
            0.99
          ]
        },
        "vignette_amount": -18.0,
        "detail": {
          "clarity": 0.12,
          "sharpening": 0.12,
          "grain": 0.1
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:scene:vivid_travel",
    "kind": "scene",
    "name": "通透鲜活",
    "category": "外景光影",
    "tags": [
      "旅拍",
      "通透",
      "鲜活",
      "外景"
    ],
    "description": "饱满明快旅拍色：温和增强自然饱和度、通透蓝天与清晰立体层次，让外景客片一眼出彩。",
    "builtin": true,
    "favorite": false,
    "swatch": "vivid_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "scene.tone_color",
      "scene.regions",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": null,
    "payload": {
      "strengths": {},
      "adjustments": {
        "color": {
          "exposure": 0.04,
          "contrast": 0.08,
          "highlights": -0.14,
          "shadows": 0.16,
          "vibrance": 0.16,
          "saturation": 0.04
        },
        "subject": {
          "exposure": 0.04,
          "shadows": 0.12
        },
        "background": {
          "contrast": 0.06,
          "vibrance": 0.12
        },
        "detail": {
          "clarity": 0.06,
          "sharpening": 0.1,
          "noise_reduction": 0.04
        }
      },
      "lut_bundle": null
    },
    "combo_refs": null,
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:combo:commercial_studio_flagship",
    "kind": "combo",
    "name": "商业棚拍旗舰",
    "category": "影棚商业",
    "tags": [
      "一键组合",
      "棚拍",
      "商业"
    ],
    "description": "一键装配「商业旗舰」人像精修 + 「影棚高级灰」光影色彩，杂志级棚拍立等可取。",
    "builtin": true,
    "favorite": false,
    "swatch": "commercial_portrait",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.makeup",
      "portrait.face_reshape",
      "portrait.clothing",
      "scene.regions",
      "scene.lighting_backdrop",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.36,
        "neutral_gray": 0.46,
        "skin_whitening": 0.48,
        "skin_tone_unify": 0.66,
        "body_skin_tone": 0.84,
        "body_skin_smoothing": 0.32,
        "body_skin_evenness": 0.44,
        "underarm_cleanup": 0.5,
        "clothing_dewrinkle": 0.34,
        "blemish_removal": 0.6,
        "shine_removal": 0.68,
        "eyeglass_glare_removal": 0.4,
        "eye_bag_removal": 0.56,
        "nasolabial_fold": 0.4,
        "fine_wrinkle_removal": 0.48,
        "smile_line_sculpt": 0.32,
        "double_chin_removal": 0.26,
        "neck_wrinkle_removal": 0.36,
        "under_eye_cleanup": 0.28,
        "dodge_burn": 0.32,
        "warmth_shift": 0.04,
        "highlight_recovery": 0.18,
        "shadow_lift": 0.22,
        "preserve_texture": 0.93,
        "eye_white": 0.36,
        "eyebrow_detail": 0.16,
        "lip_color": 0.32,
        "blush": 0.18,
        "blush_shade": "peach",
        "aegyo_sal": 0.18,
        "contour": 0.22,
        "eye_size": 0.16,
        "jaw_slim": 0.32,
        "cheekbone_slim": 0.2,
        "smooth_face_contour": 0.52,
        "smile_lift": 0.26,
        "hair_part_fill": 0.28,
        "hair_shine": 0.2,
        "hair_volume": 0.14,
        "allow_face_reshape": true,
        "allow_liquify": false,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.18
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.58
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": true,
            "strength": 0.44
          },
          "catchlight_style": "octabox"
        },
        "subject": {
          "exposure": 0.08,
          "contrast": -0.04,
          "highlights": -0.1,
          "shadows": 0.18,
          "temperature": 0.02,
          "tint": 0.02,
          "vibrance": 0.1
        },
        "background": {
          "exposure": -0.08,
          "contrast": 0.05,
          "highlights": -0.2,
          "blacks": -0.03,
          "vibrance": 0.06
        },
        "backdrop": {
          "cleanup_strength": 0.35
        },
        "relight": {
          "preset": "soft_fill",
          "strength": 24.0,
          "warmth": 6.0,
          "shadow_lift": 20.0,
          "preserve_background": 92.0
        },
        "detail": {
          "sharpening": 0.1,
          "noise_reduction": 0.06,
          "clarity": -0.03
        }
      },
      "lut_bundle": null
    },
    "combo_refs": {
      "portrait_id": "builtin:portrait:commercial_glamour",
      "portrait_strength": 1.0,
      "scene_id": "builtin:scene:studio_grey",
      "scene_strength": 1.0
    },
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:combo:forest_wedding_suite",
    "kind": "combo",
    "name": "婚礼外景森系",
    "category": "婚纱婚礼",
    "tags": [
      "一键组合",
      "婚纱",
      "森系"
    ],
    "description": "一键装配「新娘高定」全身精修 + 「婚礼森系」青墨绿植被色调，草坪林间出片利器。",
    "builtin": true,
    "favorite": false,
    "swatch": "forest_fresh",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.makeup",
      "portrait.clothing",
      "scene.hsl_grading",
      "scene.regions",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.3,
        "neutral_gray": 0.42,
        "skin_whitening": 0.42,
        "skin_tone_unify": 0.58,
        "body_skin_tone": 0.72,
        "body_skin_smoothing": 0.28,
        "body_skin_evenness": 0.42,
        "hand_beautify": 0.32,
        "underarm_cleanup": 0.44,
        "clothing_dewrinkle": 0.32,
        "clothing_lint_removal": 0.24,
        "blemish_removal": 0.58,
        "shine_removal": 0.52,
        "eye_bag_removal": 0.44,
        "nasolabial_fold": 0.34,
        "fine_wrinkle_removal": 0.4,
        "smile_line_sculpt": 0.26,
        "neck_wrinkle_removal": 0.3,
        "under_eye_cleanup": 0.28,
        "dodge_burn": 0.34,
        "warmth_shift": 0.02,
        "highlight_recovery": 0.32,
        "shadow_lift": 0.26,
        "preserve_texture": 0.95,
        "eye_white": 0.3,
        "lip_color": 0.24,
        "blush": 0.14,
        "blush_shade": "rose",
        "dewy_skin_highlight": 0.14,
        "hair_shine": 0.18,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.18
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.44
          },
          "teeth_whitening": {
            "enabled": true,
            "strength": 0.2
          },
          "catchlight": {
            "enabled": true,
            "strength": 0.28
          },
          "catchlight_style": "natural"
        },
        "subject": {
          "exposure": 0.08,
          "shadows": 0.16,
          "temperature": 0.04,
          "tint": 0.05,
          "vibrance": 0.06
        },
        "background": {
          "exposure": -0.06,
          "contrast": 0.06,
          "hsl": {
            "yellow": {
              "hue": 18,
              "saturation": -0.24,
              "lightness": -0.08,
              "saturation_limit": 0.75
            },
            "green": {
              "hue": 22,
              "saturation": -0.22,
              "lightness": -0.12,
              "saturation_limit": 0.75
            }
          }
        },
        "color_grading": {
          "shadows": {
            "hue": 168.0,
            "saturation": 10.0,
            "luminance": -2.0
          },
          "highlights": {
            "hue": 46.0,
            "saturation": 8.0,
            "luminance": 2.0
          },
          "blending": 60.0
        },
        "vignette_amount": -10.0,
        "detail": {
          "sharpening": 0.09,
          "noise_reduction": 0.04
        }
      },
      "lut_bundle": null
    },
    "combo_refs": {
      "portrait_id": "builtin:portrait:bridal_radiance",
      "portrait_strength": 1.0,
      "scene_id": "builtin:scene:forest_wedding",
      "scene_strength": 1.0
    },
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:combo:sunset_backlit_editorial",
    "kind": "combo",
    "name": "夕阳逆光写真",
    "category": "外景光影",
    "tags": [
      "一键组合",
      "逆光",
      "夕阳"
    ],
    "description": "一键装配「原生质感」人像 + 「暖阳逆光」黄金夕阳光效，温润通透不塑料。",
    "builtin": true,
    "favorite": false,
    "swatch": "backlit_warm",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.lighting_backdrop",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.16,
        "neutral_gray": 0.2,
        "skin_whitening": 0.14,
        "skin_tone_unify": 0.24,
        "blemish_removal": 0.46,
        "shine_removal": 0.26,
        "eye_bag_removal": 0.22,
        "nasolabial_fold": 0.16,
        "fine_wrinkle_removal": 0.2,
        "smile_line_sculpt": 0.14,
        "under_eye_cleanup": 0.2,
        "dodge_burn": 0.2,
        "warmth_shift": 0.04,
        "highlight_recovery": 0.26,
        "shadow_lift": 0.18,
        "preserve_texture": 0.96,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.14
          },
          "outer_flyaway_removal": {
            "enabled": false,
            "strength": 0.0
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight_style": "natural"
        },
        "color": {
          "exposure": 0.06,
          "contrast": -0.04,
          "highlights": -0.32,
          "shadows": 0.3,
          "temperature": 0.12,
          "tint": 0.02,
          "vibrance": 0.1
        },
        "color_grading": {
          "shadows": {
            "hue": 32.0,
            "saturation": 8.0,
            "luminance": 2.0
          },
          "highlights": {
            "hue": 42.0,
            "saturation": 16.0,
            "luminance": 4.0
          },
          "blending": 66.0
        },
        "relight": {
          "preset": "warm_sunset",
          "strength": 24.0,
          "warmth": 22.0,
          "shadow_lift": 24.0,
          "preserve_background": 88.0
        },
        "detail": {
          "clarity": -0.04,
          "sharpening": 0.07,
          "noise_reduction": 0.04
        }
      },
      "lut_bundle": null
    },
    "combo_refs": {
      "portrait_id": "builtin:portrait:natural_raw",
      "portrait_strength": 1.0,
      "scene_id": "builtin:scene:golden_backlit",
      "scene_strength": 1.0
    },
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:combo:japanese_airy_girl",
    "kind": "combo",
    "name": "日系清透少女",
    "category": "清新日系",
    "tags": [
      "一键组合",
      "日系",
      "清新"
    ],
    "description": "一键装配「清透白皙」水光肌理 + 「日系清透」青蓝高调影调，校园海边小清新。",
    "builtin": true,
    "favorite": false,
    "swatch": "japanese_airy",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.makeup",
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.32,
        "neutral_gray": 0.38,
        "skin_whitening": 0.46,
        "skin_tone_unify": 0.54,
        "body_skin_tone": 0.52,
        "blemish_removal": 0.58,
        "shine_removal": 0.44,
        "eye_bag_removal": 0.46,
        "nasolabial_fold": 0.32,
        "fine_wrinkle_removal": 0.36,
        "smile_line_sculpt": 0.24,
        "under_eye_cleanup": 0.3,
        "dodge_burn": 0.26,
        "warmth_shift": -0.02,
        "highlight_recovery": 0.22,
        "shadow_lift": 0.28,
        "preserve_texture": 0.94,
        "eye_white": 0.28,
        "lip_color": 0.28,
        "lipstick_shade": "peach",
        "blush": 0.16,
        "blush_shade": "peach",
        "aegyo_sal": 0.16,
        "dewy_skin_highlight": 0.18,
        "hair_shine": 0.18,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.16
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.38
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": true,
            "strength": 0.26
          },
          "catchlight_style": "window"
        },
        "color": {
          "exposure": 0.16,
          "contrast": -0.14,
          "highlights": -0.18,
          "shadows": 0.28,
          "blacks": 0.1,
          "temperature": -0.05,
          "tint": 0.01,
          "vibrance": 0.06,
          "saturation": -0.08,
          "hsl": {
            "aqua": {
              "hue": -6,
              "saturation": 0.12,
              "lightness": 0.08,
              "saturation_limit": 0.72
            },
            "blue": {
              "hue": -8,
              "saturation": 0.08,
              "lightness": 0.1,
              "saturation_limit": 0.72
            },
            "green": {
              "hue": 12,
              "saturation": -0.14,
              "lightness": 0.06,
              "saturation_limit": 0.7
            }
          }
        },
        "color_grading": {
          "shadows": {
            "hue": 205.0,
            "saturation": 12.0,
            "luminance": 6.0
          },
          "highlights": {
            "hue": 44.0,
            "saturation": 6.0,
            "luminance": 2.0
          },
          "blending": 68.0
        },
        "detail": {
          "clarity": -0.08,
          "sharpening": 0.06,
          "noise_reduction": 0.04,
          "grain": 0.08
        }
      },
      "lut_bundle": null
    },
    "combo_refs": {
      "portrait_id": "builtin:portrait:porcelain_glow",
      "portrait_strength": 1.0,
      "scene_id": "builtin:scene:japanese_airy",
      "scene_strength": 1.0
    },
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:combo:family_child_safe",
    "kind": "combo",
    "name": "家庭亲子柔护",
    "category": "护童专属",
    "tags": [
      "一键组合",
      "亲子",
      "护童"
    ],
    "description": "一键装配「幼童柔护」（强护童锁）+ 「奶油法式」温柔暖调，珍藏真实童真与温情。",
    "builtin": true,
    "favorite": false,
    "swatch": "child_safe",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "scene.tone_color",
      "scene.hsl_grading",
      "scene.lighting_backdrop",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": true,
    "look": "natural",
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 0.85,
        "male": 0.75,
        "child": 1.0,
        "senior": 0.7
      },
      "role_overrides": {
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.08,
        "neutral_gray": 0.06,
        "skin_whitening": 0.05,
        "skin_tone_unify": 0.1,
        "blemish_removal": 0.15,
        "under_eye_cleanup": 0.08,
        "dodge_burn": 0.1,
        "warmth_shift": 0.04,
        "highlight_recovery": 0.24,
        "shadow_lift": 0.18,
        "preserve_texture": 0.96,
        "allow_liquify": false,
        "allow_face_reshape": false,
        "allow_body_reshape": false
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.1
          },
          "outer_flyaway_removal": {
            "enabled": false,
            "strength": 0.0
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight_style": "natural"
        },
        "color": {
          "exposure": 0.1,
          "contrast": -0.08,
          "highlights": -0.12,
          "shadows": 0.22,
          "blacks": 0.05,
          "temperature": 0.04,
          "tint": 0.03,
          "vibrance": 0.04,
          "saturation": -0.05
        },
        "color_grading": {
          "shadows": {
            "hue": 34.0,
            "saturation": 7.0,
            "luminance": 4.0
          },
          "highlights": {
            "hue": 28.0,
            "saturation": 6.0,
            "luminance": 2.0
          },
          "blending": 62.0
        },
        "backdrop": {
          "cleanup_strength": 0.28
        },
        "detail": {
          "sharpening": 0.06,
          "noise_reduction": 0.06,
          "clarity": -0.06
        }
      },
      "lut_bundle": null
    },
    "combo_refs": {
      "portrait_id": "builtin:portrait:child_safe",
      "portrait_strength": 1.0,
      "scene_id": "builtin:scene:creamy_french",
      "scene_strength": 1.0
    },
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  },
  {
    "schema": "portrait-craft.preset",
    "version": 2,
    "id": "builtin:combo:id_photo_standard",
    "kind": "combo",
    "name": "标准证件照",
    "category": "证件形象",
    "tags": [
      "一键组合",
      "证件照",
      "形象照"
    ],
    "description": "一键装配「证件精修」对称与去反光 + 「纯白高调」洁净明快影调，自然上镜不失真。",
    "builtin": true,
    "favorite": false,
    "swatch": "bridal_luminous",
    "author": {
      "name": "Portrait Craft Studio",
      "url": "https://portraitcraft.dev",
      "license": "CC0-1.0"
    },
    "origin": {
      "source": "native",
      "imported_at": null,
      "fidelity_note": "100% 白盒参数，支持自由叠加与微调",
      "source_filename": null
    },
    "scopes": [
      "portrait.skin",
      "portrait.wrinkle_detail",
      "portrait.face_reshape",
      "portrait.clothing",
      "scene.tone_color",
      "scene.regions",
      "scene.lighting_backdrop",
      "scene.detail_effects"
    ],
    "default_strength": 1.0,
    "child_safe": false,
    "look": "natural",
    "role_profiles": {
      "auto_adapt": true,
      "multipliers": {
        "female": 1.0,
        "male": 0.65,
        "child": 0.35,
        "senior": 0.6
      },
      "role_overrides": {
        "male": {
          "lipstick": 0.0,
          "blush": 0.0,
          "eyeshadow": 0.0,
          "aegyo_sal": 0.0
        },
        "child": {
          "allow_face_reshape": false,
          "allow_body_reshape": false,
          "allow_liquify": false,
          "smooth_face_contour": 0.0
        }
      }
    },
    "payload": {
      "strengths": {
        "skin_smoothing": 0.22,
        "neutral_gray": 0.32,
        "skin_whitening": 0.26,
        "skin_tone_unify": 0.42,
        "blemish_removal": 0.56,
        "shine_removal": 0.52,
        "eyeglass_glare_removal": 0.55,
        "eye_bag_removal": 0.4,
        "nasolabial_fold": 0.24,
        "fine_wrinkle_removal": 0.26,
        "neck_wrinkle_removal": 0.22,
        "under_eye_cleanup": 0.28,
        "dodge_burn": 0.24,
        "warmth_shift": 0.0,
        "highlight_recovery": 0.26,
        "shadow_lift": 0.24,
        "preserve_texture": 0.95,
        "eye_white": 0.22,
        "lip_color": 0.18,
        "eye_symmetry": 0.32,
        "brow_symmetry": 0.32,
        "head_tilt_correct": 0.38,
        "clothing_dewrinkle": 0.32,
        "clothing_lint_removal": 0.3,
        "allow_face_reshape": true,
        "allow_liquify": false,
        "auto_subject_adaptation": true
      },
      "adjustments": {
        "facial_details": {
          "flyaway_removal": {
            "enabled": true,
            "strength": 0.24
          },
          "outer_flyaway_removal": {
            "enabled": true,
            "strength": 0.52
          },
          "teeth_whitening": {
            "enabled": false,
            "strength": 0.0
          },
          "catchlight": {
            "enabled": true,
            "strength": 0.18
          },
          "catchlight_style": "natural"
        },
        "color": {
          "exposure": 0.1,
          "contrast": -0.06,
          "highlights": -0.22,
          "shadows": 0.22,
          "whites": 0.08,
          "temperature": -0.02,
          "tint": 0.02,
          "vibrance": 0.06
        },
        "subject": {
          "exposure": 0.05,
          "shadows": 0.14,
          "highlights": -0.12
        },
        "background": {
          "highlights": -0.16,
          "hsl": {
            "yellow": {
              "hue": 6,
              "saturation": -0.14,
              "lightness": 0.06,
              "saturation_limit": 0.75
            },
            "green": {
              "hue": 10,
              "saturation": -0.16,
              "lightness": 0.04,
              "saturation_limit": 0.75
            }
          }
        },
        "relight": {
          "preset": "soft_fill",
          "strength": 18.0,
          "warmth": 4.0,
          "shadow_lift": 18.0,
          "preserve_background": 94.0
        },
        "detail": {
          "sharpening": 0.08,
          "noise_reduction": 0.05,
          "clarity": -0.03
        }
      },
      "lut_bundle": null
    },
    "combo_refs": {
      "portrait_id": "builtin:portrait:id_clean",
      "portrait_strength": 1.0,
      "scene_id": "builtin:scene:high_key_pure",
      "scene_strength": 1.0
    },
    "thumbnail": null,
    "created_at": "2026-12-09T00:00:00Z",
    "updated_at": "2026-12-09T00:00:00Z"
  }
];
