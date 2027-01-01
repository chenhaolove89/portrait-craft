# Portrait Craft 开放式可叠加预设生态架构与分期路线图

> **历史文档 / 截至 2026-12-10**（2027-01-01 归档）。下文保留当时的设计、进度和验收目标。当前使用方法见[架构与使用指南](architecture-and-usage.md)和[更新记录](../CHANGELOG.md)。
>
> **与 `9dbab24` 对照**　[传统预设](../backend/src/portrait_craft/core/presets.py)现有 16 项，[v2 预设](../backend/src/portrait_craft/core/builtin_presets_v2.py)已扩充至人像 18、场景 36、组合 20，共 74 项。官网已迁至 [React 前端](../website/src/App.tsx)，分享码实现见 [shareCodeV2.ts](../website/src/data/shareCodeV2.ts)。下文的 8 项和 10/15/6 是旧基线与阶段计划。

> **适用范围**：`backend`（Python 引擎与本地资产库）、`apps/desktop`（Tauri v2 桌面端工作台）、`website`（开放社区预设广场）  
> **立项日期**：2026-12-09  
> **关联文档**：[architecture-and-usage.md](./architecture-and-usage.md) · [commercial-benchmark-roadmap.md](./commercial-benchmark-roadmap.md)

---

## 一、背景与立项目标

### 1.1 现状盘点与核心痛点
基于当前代码基线（`v0.2.2`），Portrait Craft 已具备高度模块化的底层参数域（`RetouchStrengths`、`EditSettings`、`face_edits`）、`recipeSync.ts` 分组同步、基础 Lightroom `.xmp` 导入（`xmpPresetImporter.ts`）、3D `.cube` LUT 托管库（`core/luts.py`）以及官网 `PC1-` 分享码广场（旧版入口现已迁至 [官网前端](../website/src/App.tsx)）。但在真实商业修图体验上存在四大短板：

1. **预设总量偏少且僵化**：内置预设仅 8 套写死在 `backend/src/portrait_craft/core/presets.py`（`BUILTIN_PRESETS`）。
2. **全量覆盖，无法叠加**：内置预设与自定义预设（`PresetLibrary.tsx`）点击即全量覆盖整份 `WorkbenchRecipe`——切换色调会冲掉人像精修，换人像参数又会丢失调色。
3. **存储与生态受限**：用户预设存放在浏览器 `localStorage`（`portrait-craft.recipes.v1`，受约 5 MB 空间上限约束），无法自由拖拽预设包/目录管理；官网社区与桌面端之间仍需手动复制粘贴 `PC1-` 分享码，缺少端内逛广场与一键安装。
4. **外部商业预设兼容不足**：Lightroom 仅覆盖基础 `.xmp` 且会连带绑定人像基准；尚不支持 `.lrtemplate`、手机 LR `.dng`、Photoshop（`.acv` 曲线/查找表）、DaVinci Resolve（一等公民 LUT 与 `.drx`）、Capture One（`.costyle`）以及像素蛋糕（PixCake）等封闭软件的色彩与人像预设迁移。

### 1.2 核心设计原则（防跑偏红线）
后续所有 Phase 的数据结构、UI 交互、导入解析与社区功能，**必须严格遵守以下 5 条不可妥协的红线**：

1. **白盒真数值优先（White-box First）**
   - 根治像素蛋糕等软件“套了调色预设后右侧滑块纹丝不动、无法二次微调”的痛点。
   - 凡是原生预设及可映射的商业预设，**应用瞬间直接将真实数值写入工作台实际滑块**（曝光、色温、曲线、8色 HSL、三向色轮、相机校准、分区调色、打光、磨皮、美型等全部透明可见）。
   - 即使是外部黑盒 3D LUT（达芬奇/PS/像素蛋糕克隆），也必须保持全部白盒调色滑块持续可调，并提供“白盒参数反解”将其尽量拆解回可手工精调的真实滑块。
2. **正交槽位叠加（A 方案：清晰槽位式）**
   - 主工作台采用清晰直觉的**双主槽位 + 组合入口**：`[人物预设槽位]` 与 `[场景/色彩预设槽位]` 严格正交、互不覆盖；`组合预设` 本质上是显式展开或同时装配到“人物 + 场景”两槽位，而不是黑盒第三层。
3. **槽位强度与手工微调无损共存**
   - 套用预设后，用户随时可以直接拖动右侧任意滑块进行手工精调；槽位强度滑块（`0%–150%`）与手工增量相互尊重、互不冲刷。
4. **护童锁不变量（Child-Safe Invariant）**
   - 无论通过任何本地导入、槽位叠加、像素蛋糕反推还是社区一键安装，一旦命中儿童角色或 `child_safe` 预设约束，后端与前端必须强制执行 `CHILD_SAFE_MAX_SKIN_SMOOTHING` / `CHILD_SAFE_MAX_WRINKLE_SCULPT` / `CHILD_SAFE_MAX_WHITENING` 及禁用液化/美型底线。
5. **开放格式 + 合法合规**
   - 自有格式明文可读（UTF-8 JSON `.pcpreset`），严格向下兼容现有 v1 `preset-library` 与 `PC1-` 分享码。
   - 针对像素蛋糕等闭源/云端口令软件，**严禁逆向、抓包、破解或调用其私有云端接口**，全部通过合法合规的技术路径实现迁移（开放 `.xmp`/`.cube` 互通、Hald CLUT 标准色卡提取、原图/成片视觉反推、参数截图识别映射）。

---

## 二、核心架构设计（Schema v2 与叠加语义）

### 2.1 预设分类体系（4 种预设类型）

| 类型 (`kind`) | 定位 | 作用槽位 | 典型示例 |
| :--- | :--- | :--- | :--- |
| **`portrait`**（人物预设） | 仅影响人像皮肤、祛纹细节、妆容、五官/美体塑形与衣物整理 | 人物槽位 | 商业杂志、自然原生、新娘高定、男士质感、幼童柔护、长辈自然 |
| **`scene`**（场景/色彩预设） | 仅影响画面影调、色彩、分区调色、重打光、背景虚化/背景板、LUT 与画质胶片感 | 场景槽位 | 影棚高级灰、暖阳逆光、富士青绿、柯达胶片、日系通透、婚礼森系 |
| **`combo`**（组合预设） | 同时包含人物与场景域（可内联参数或引用 `portrait_ref` + `scene_ref`） | 同时装配两槽位 | 婚纱外景一键成片、标准证件照、亲子纪实 |
| **`modifier`**（专项微调） | 仅勾选单一子板块（如纯妆容、纯美型、纯打光、纯曲线） | 按勾选域局部覆写对应槽位子集 | 蜜桃元气妆、顶逆轮廓光、PS 胶片曲线 |

### 2.2 参数域与作用域白名单（Scope Registry）
所有预设均通过 `scopes: PresetScope[]` 显式声明“本预设管辖哪些板块”。**未出现在 `scopes` 中的字段，在套用时绝对不得修改目标配方中的现有值**。前后端共享同一份静态白名单（对齐 `parameterRegistry.ts` 与 `core/models.py` / `core/edit_settings.py`）：

#### A. 人物域（`portrait` 槽位管辖）
| Scope ID | 商业分组名称 | 精确对应字段 |
| :--- | :--- | :--- |
| `portrait.skin` | 皮肤与自适应美白 | `strengths`: `skin_smoothing`, `neutral_gray`, `skin_whitening`, `skin_tone_unify`, `body_skin_tone`, `body_skin_smoothing`, `body_skin_evenness`, `hand_beautify`, `blemish_removal`, `freckle_reduction`, `mole_removal`, `preserve_texture`, `warmth_shift`, `highlight_recovery`, `shadow_lift` |
| `portrait.wrinkle_detail` | 祛纹、油光与面部细节 | `strengths`: `shine_removal`, `eyeglass_glare_removal`, `eye_bag_removal`, `nasolabial_fold`, `fine_wrinkle_removal`, `smile_line_sculpt`, `double_chin_removal`, `neck_wrinkle_removal`, `under_eye_cleanup`, `dodge_burn`, `eye_white`, `eye_redness_removal`, `teeth_whitening`, `teeth_neatness`, `gummy_smile_reduce`, `lip_color`, `lip_wrinkle_smooth`, `eyebrow_detail`, `hair_part_fill`, `hairline_fluff_fill`, `hair_shine`, `white_hair_darken`, `hair_root_touchup`, `underarm_cleanup`<br>`adjustments.facial_details`: `flyaway_removal`, `outer_flyaway_removal`, `teeth_whitening`, `catchlight`, `catchlight_style` |
| `portrait.makeup` | 精致美妆 | `strengths`: `lipstick`, `lipstick_shade`, `lipstick_finish`, `blush`, `blush_shade`, `eyeshadow`, `aegyo_sal`, `contour`, `eyebrow_fill`, `iris_clarity`, `contact_lens_tint`, `contact_lens_shade`, `dewy_skin_highlight` |
| `portrait.face_reshape` | 五官与脸型美型 | `strengths`: `allow_face_reshape`, `allow_liquify` + `FACE_GEOMETRY_FIELDS`（16 项） |
| `portrait.body_reshape` | 体态与全身美型 | `strengths`: `allow_body_reshape` + `BODY_GEOMETRY_FIELDS`（12 项） |
| `portrait.clothing` | 衣物整理 | `strengths`: `clothing_dewrinkle`, `clothing_lint_removal` |

#### B. 场景 / 色彩域（`scene` 槽位管辖）
| Scope ID | 商业分组名称 | 精确对应字段 |
| :--- | :--- | :--- |
| `scene.tone_color` | 基础曝光、影调、色温与曲线 | `adjustments.color`: `exposure`, `contrast`, `highlights`, `shadows`, `whites`, `blacks`, `temperature`, `tint`, `vibrance`, `saturation`, `black_point`, `white_point`, `gamma`, `curve`, `curve_red`, `curve_green`, `curve_blue` |
| `scene.hsl_grading` | 8色 HSL、三向色轮与相机校准 | `adjustments.color.hsl`, `adjustments.color_grading`, `adjustments.camera_calibration`, `adjustments.defringe` |
| `scene.regions` | 主体 / 背景 / 衣物分区调色 | `adjustments.subject`, `adjustments.background`, `adjustments.clothing` |
| `scene.lighting_backdrop` | 虚拟重打光、景深虚化与背景板 | `adjustments.relight`, `adjustments.backdrop`, `adjustments.background_blur`, `adjustments.background_blur_mode`, `adjustments.depth_focal_plane`, `adjustments.depth_auto_focus`, `adjustments.depth_aperture` |
| `scene.lut` | 3D LUT 色彩查找表 | `adjustments.lut`（含 `asset_id` 与 `strength`；导出包可内嵌对应 `.cube` 内容以便跨机无损迁移） |
| `scene.detail_effects` | 清晰度、锐化、降噪、颗粒、去雾与暗角 | `adjustments.detail`, `adjustments.dehaze`, `adjustments.vignette_amount`, `adjustments.vignette_midpoint`, `adjustments.vignette_feather`, `adjustments.restore` |

#### C. 禁止自动混入通用预设的“单图强绑定字段”
以下字段与具体照片的构图坐标或本机绝对路径强绑定，**默认剥离，不随普通预设保存与分享**（仅当用户显式勾选“导出含局部蒙版”时允许本地备份）：
- `adjustments.framing`（裁切框、旋转角）
- `adjustments.local_adjustments`（手动画笔蒙版）、`repairs`、`mask_corrections`、`dodge_burn_strokes`、`frequency_separation`、`liquify_strokes`、`liquify_freeze_strokes`
- `face_edits`（单图人脸序号覆写，改由人物预设的 `role_profiles` 通用化表达）
- `color_match.reference_path`（跨机失效的本地参考图绝对路径）

---

### 2.3 开放文件格式规范（`.pcpreset` / Schema v2）

文件扩展名统一采用 **`.pcpreset`**（标准 UTF-8 JSON，MIME `application/vnd.portrait-craft.preset+json`，同时接受 `.json`），多预设及带 LUT 资源包采用 **`.pcpack.zip`**（含 `manifest.json` + `presets/*.pcpreset` + `luts/*.cube`）。

```jsonc
{
  "schema": "portrait-craft.preset",
  "version": 2,
  "id": "builtin:scene:fuji_classic_chrome",
  "kind": "scene", // "portrait" | "scene" | "combo" | "modifier"
  "name": "富士青绿胶片",
  "category": "胶片复古",
  "tags": ["外景", "胶片", "青绿", "日系"],
  "description": "压缩高光并赋予暗部通透青绿层次，适合阴天与城市外景人像。",
  "author": {
    "name": "Portrait Craft Studio",
    "url": "https://portraitcraft.dev",
    "license": "CC0-1.0"
  },
  "origin": {
    "source": "native", // "native" | "lightroom_xmp" | "lightroom_lrtemplate" | "lightroom_dng" | "capture_one" | "photoshop_acv" | "davinci_lut" | "davinci_drx" | "hald_clut" | "image_pair_infer" | "screenshot_ocr" | "legacy_v1"
    "imported_at": "2026-12-09T20:00:00Z",
    "fidelity_note": "100% 白盒参数"
  },
  "scopes": ["scene.tone_color", "scene.hsl_grading", "scene.detail_effects"],
  "default_strength": 1.0,
  "child_safe": false,
  // 仅 kind="portrait" 或 "combo" 时可选：分角色自动适应配置（Phase 1 预留 Schema 坑位）
  "role_profiles": {
    "auto_adapt": true,
    "multipliers": {
      "female": 1.0,
      "male": 0.65,
      "child": 0.35,
      "senior": 0.60
    },
    "role_overrides": {
      "male": { "lipstick": 0.0, "blush": 0.0, "eyeshadow": 0.0, "aegyo_sal": 0.0 },
      "child": { "allow_face_reshape": false, "allow_body_reshape": false, "allow_liquify": false }
    }
  },
  // 仅包含 scopes 声明范围内的真实白盒参数增量（未声明字段省略）
  "payload": {
    "strengths": {},
    "adjustments": {
      "color": {
        "contrast": 0.12,
        "highlights": -0.22,
        "shadows": 0.14,
        "saturation": -0.08,
        "hsl": {
          "green": { "hue": 14, "saturation": -0.24, "lightness": -0.06, "saturation_limit": 1.0 },
          "blue": { "hue": -8, "saturation": -0.15, "lightness": -0.04, "saturation_limit": 1.0 }
        }
      },
      "color_grading": {
        "shadows": { "hue": 188, "saturation": 14, "luminance": -4 }
      },
      "detail": { "grain": 0.18 }
    },
    // 可选：当 scopes 包含 scene.lut 且需要打包便携分发时附带 LUT 引用元数据
    "lut_bundle": {
      "asset_id": "<sha256>",
      "name": "Residual_Film_01",
      "strength": 0.35,
      "embedded_cube_relpath": "luts/<sha256>.cube"
    }
  },
  // 仅 kind="combo" 时可选：引用已安装的人物/场景槽位预设（同时可内联 payload 兜底）
  "combo_refs": {
    "portrait_id": null,
    "portrait_strength": 1.0,
    "scene_id": null,
    "scene_strength": 1.0
  },
  "thumbnail": "data:image/jpeg;base64,...",
  "created_at": "2026-12-09T20:00:00Z",
  "updated_at": "2026-12-09T20:00:00Z"
}
```

---

### 2.4 “白盒真实值 + 槽位强度 + 手工增量”合成数学规范

这是确保**套预设后滑块真实改变、且强度滑块与手工精调互不打架**的核心引擎机制。前端在工作台会话态维护一份轻量的槽位绑定上下文 `PresetSlotState`（不影响后端渲染协议，后端永远只接收最终合成好的真实 `WorkbenchRecipe`！）：

```ts
interface ActivePresetSlot {
  presetId: string;
  name: string;
  kind: "portrait" | "scene";
  scopes: PresetScope[];
  strength: number;        // 0.0 ~ 1.5，默认 1.0
  enabled: boolean;        // 一键临时开关对比效果
  baseline: PartialRecipe; // 该预设在 strength=1.0 时声明的真实参数快照
  manualDelta: PartialRecipeDelta; // 用户套用后在该槽位字段上的手工修正增量
  modified: boolean;       // manualDelta 非空时为 true，UI 显示“已微调”徽标
}
```

#### 精确合成公式（按字段数据类型定义，避免歧义）
令 $N_k$ 为字段 $k$ 的**中性默认值**（例如 `exposure` 为 `0`，`preserve_texture` 为 `0.92`，`gamma`/`white_point` 为 `1.0`，曲线为 `[0, 0.25, 0.5, 0.75, 1]`），$B_k$ 为预设在 100% 强度下的基线值，$s \in [0, 1.5]$ 为槽位强度（禁用时 $s = 0$），$\Delta_k$ 为用户手工增量：

1. **连续标量参数**（曝光、磨皮、美白、HSL 偏移、饱和度、暗角、色轮饱和度/明度等）：
   $$V_k = \operatorname{clamp}\Big( N_k + (B_k - N_k) \cdot s + \Delta_k,\; \min_k,\; \max_k \Big)$$
   - 当用户把滑块从当前值 $V_k^{\text{old}}$ 手动拖到目标值 $V_k^{\text{new}}$ 时，反算并更新手工增量：
     $$\Delta_k \leftarrow V_k^{\text{new}} - \Big(N_k + (B_k - N_k) \cdot s\Big)$$
   - **效果验证**：预设曝光 `+0.30`（$s=1.0$），右侧滑块真实显示 `+0.30`。用户手工拉到 `+0.50`，则 $\Delta = +0.20$。此时若用户把场景槽位强度降到 $50\%$，曝光真实值平滑变为 `0.30 × 0.5 + 0.20 = +0.35`——预设风格减半，但用户手动补的亮度完全保留！
2. **5 点色调曲线 / RGB 曲线**（`curve`, `curve_red`, `curve_green`, `curve_blue`）：
   - 对 5 个采样点 $i \in \{0..4\}$ 相对恒等线 $I_i = i / 4$ 逐点插值：$V_i = \operatorname{clamp}(I_i + (B_i - I_i) \cdot s + \Delta_i, 0, 1)$。
3. **色轮色相（`hue` 角度）与非连续枚举/布尔值**（`lipstick_shade`、`blush_shade`、`catchlight_style`、`relight.preset`、`allow_face_reshape`、`facial_details.*.enabled`）：
   - 角度/枚举值不做乘性缩放，直接取用预设值（用户手改后覆盖为手工值）；
   - 开关与强度联动：当 $s = 0$ 或 `enabled = false` 时等效关闭；只要用户未手动关闭，按 $s > 0$ 启用预设配置。
4. **3D LUT 强度**：
   - `effective_lut_strength = clamp(B_lut_strength * s + delta_lut_strength, 0, 1)`。
5. **切换同槽位预设时的策略**：
   - 清空该槽位旧 `baseline` 与 `manualDelta`，把该槽位涉及的所有旧 `scopes` 字段先归位至中性值，再写入新预设的 `baseline`；**另一槽位的参数与手工微调 100% 保持原封不动**。
   - 每次切换/微调正常进入现有撤销/重做历史栈（`Ctrl+Z` 一键还原）。
6. **双击滑块复位语义升级**：
   - 双击任意滑块时：若属于当前激活槽位管辖的字段，优先复位该字段的 `manualDelta = 0`（回到当前预设强度下的基准值）；若已处于预设基准值再双击，则归零/回到中性默认值。

---

## 三、本地开放存储架构与 API 规划

### 3.1 本地托管目录结构（取代 `localStorage`）
参照并复用 [core/luts.py](../backend/src/portrait_craft/core/luts.py) 中成熟的原子写入与路径安全机制（`PathGuard`、禁止路径穿越、体积上限校验），在用户数据目录下建立开放预设根目录（如 `%APPDATA%/PortraitCraft/library/` 或 `PORTRAIT_CRAFT_DATA_DIR/library/`，界面提供「打开本地预设文件夹」快捷按钮）：

```text
<data_dir>/library/
├── presets/
│   ├── portrait/          # 用户自定义与导入的人物预设 (*.pcpreset)
│   ├── scene/             # 用户自定义与导入的场景/色彩预设 (*.pcpreset)
│   ├── combo/             # 组合预设 (*.pcpreset)
│   └── modifier/          # 专项微调预设 (*.pcpreset)
├── luts/                  # 现有 SHA-256 托管 3D LUT 库 (*.cube + *.json)
├── thumbnails/            # 持久化预设缩略图缓存
├── feeds/                 # 社区与第三方订阅源本地缓存 (etag + JSON)
└── index.json             # 轻量内存/磁盘索引缓存（目录有变动自动增量重建）
```

- **无缝迁移**：桌面端首次升级启动时，自动读取 `localStorage["portrait-craft.recipes.v1"]` 中的存量用户预设，转换为 Schema v2（标记 `origin.source = "legacy_v1"`）并调用后端批量入库，迁移成功后保留只读备份键防止数据丢失。
- **即放即用**：支持直接往上述文件夹拷入 `.pcpreset` / `.xmp` / `.cube` 等文件，工作台提供「重新扫描目录」与直接拖拽文件/文件夹/ZIP 导入。

### 3.2 后端 API 扩展规划（`backend/src/portrait_craft/api/app.py`）
保持现有 `/presets` 与 `/assets/luts` 完全向后兼容，按阶段增量新增 `/api/presets/v2/*` 路由族：

| 阶段 | 方法与路径 | 功能说明 |
| :---: | :--- | :--- |
| **P1** | `GET /api/presets/v2` | 返回内置 + 本地全部 v2 预设清单（支持按 `kind` / `category` / `source` / `tag` 过滤） |
| **P1** | `POST /api/presets/v2` | 保存/新建本地 `.pcpreset`（带严格 Pydantic v2 Schema 与护童边界校验） |
| **P1** | `PUT /api/presets/v2/{id}` / `DELETE /api/presets/v2/{id}` | 更新、重命名、收藏、删除本地预设（内置预设不可删除，仅可复制为副本） |
| **P1** | `POST /api/presets/v2/migrate-legacy` | 一次性导入旧版 `localStorage` 预设列表 |
| **P1** | `POST /api/presets/v2/export-pack` | 将选中预设（连同依赖的 `.cube` LUT）打包为便携 `.pcpack.zip` |
| **P1** | `POST /api/presets/v2/thumbnails` | 基于当前打开的照片批量实时渲染人物/场景/组合 v2 预设缩略图（复用现有 LRU 缓存） |
| **P2** | `POST /api/presets/v2/import` | 统一多格式导入入口（`.pcpreset`/`.json`/`.pcpack.zip`/`.xmp`/`.lrtemplate`/`.dng`/`.costyle`/`.copreset`/`.acv`/`.amp`/`.cube`/`.3dl`/`.look`/`.drx`），返回入库预设与详细**字段映射诊断报告** |
| **P3** | `GET /api/community/feeds` & `POST /api/community/feeds` | 管理官方社区源与第三方订阅源 URL、拉取与缓存社区目录 |
| **P4** | `GET /api/migrate/hald-clut` | 导出标准 Hald CLUT 基准色卡 PNG（支持 Level 6 / Level 8，用于投入像素蛋糕等外部软件） |
| **P4** | `POST /api/migrate/hald-clut/extract` | 上传外部软件处理后的色卡图 → 反算 3D LUT + 可选「白盒参数拆解」→ 生成 `scene` 预设 |
| **P4** | `POST /api/migrate/lut-decompose` | 将任意已入库 3D LUT 白盒拆解为真实调色滑块 + 轻残差 LUT |
| **P4** | `POST /api/migrate/infer-pair` | 上传同一张照片的「原图 + 像素蛋糕成片」→ 分别反推 `portrait` 人物预设与 `scene` 色彩预设 |
| **P4** | `POST /api/migrate/parse-panel-image` | 上传像素蛋糕人像参数面板截图 → 识别参数项并按映射表生成可核对的 `portrait` 预设草稿 |

---

## 四、跨商业软件与像素蛋糕无缝导入技术架构

### 4.1 统一导入管线（`ImporterRegistry`）

```mermaid
flowchart LR
    Input["拖入文件 / 文件夹 / ZIP / 分享码"] --> Sniff["格式嗅探器 (后缀 + 文件头魔数)"]
    Sniff --> LR["Lightroom / ACR<br/>.xmp / .lrtemplate / .dng"]
    Sniff --> PS["Photoshop<br/>.acv / .amp / .cube / .3dl"]
    Sniff --> DR["DaVinci Resolve<br/>.cube / .3dl / .look / .drx"]
    Sniff --> C1["Capture One<br/>.costyle / .copreset"]
    Sniff --> PC["Portrait Craft<br/>.pcpreset / .json / .pcpack.zip / PC1 / PC2"]
    Sniff --> PX["封闭软件迁移 (Phase 4)<br/>Hald CLUT / 双图反推 / 截图映射"]
    LR & PS & DR & C1 & PC & PX --> Norm["标准化为 PresetV2 (含 Scopes + 映射报告)"]
    Norm --> Validate["Pydantic v2 校验 + 护童约束 + LUT 托管入库"]
    Validate --> Store["写入本地库并立即可在槽位叠加微调"]
```

每次导入完成后，UI 给出清晰的**导入诊断摘要**（例如：`已映射 28 项真实滑块参数 · 2 项近似转换 · 1 项目标软件专属局部参数已跳过`），让修图师心里完全有底。

### 4.2 各商业软件格式映射规范

| 软件生态 | 支持格式 | 解析策略（全本地、无第三方闭源依赖） | 落地形态 |
| :--- | :--- | :--- | :--- |
| **Lightroom / ACR** | `.xmp` | 升级现有 `xmpPresetImporter` 并后端统一化：映射基本影调、相对/绝对色温、5 点曲线 + 参数化曲线、8 色 HSL、三向色轮/旧版分离色调、相机校准、清晰度/纹理/锐化/降噪/颗粒、去雾、暗角 | **纯 `scene` 白盒预设**（不碰人物域） |
| **Lightroom 经典** | `.lrtemplate` | 编写纯安全词法解析器解析 Lua 表结构（`s = { settings = { ... } }`，**严禁 `eval`/执行脚本**），复用 XMP 数值映射表 | 纯 `scene` 白盒预设 |
| **Lightroom 移动端** | `.dng` | 直接扫描 DNG/TIFF 头中 IFD0 Tag `700` 或 `<x:xmpmeta>...</x:xmpmeta>` 字节片段提取 XMP（无需解码完整 RAW，毫秒级） | 纯 `scene` 白盒预设 |
| **Photoshop** | `.acv` / `.amp` | 按 Adobe 公开二进制规范解析主通道与 R/G/B 曲线锚点，采用单调三次 Hermite 插值（PCHIP）高保真重采样到白盒曲线 | `modifier`（纯曲线）或 `scene` 白盒预设 |
| **Photoshop / 达芬奇** | `.cube` / `.3dl` / `.look` | 扩展 `core/luts.py`：兼容 1D+3D 组合 `.cube`（自动烘焙 1D 预曲线进 3D 格点）、Autodesk `.3dl`、Adobe `.look` XML；自动登记为 `LutAsset` 并生成封装该 LUT 的 `scene` 预设，支持可选「白盒拆解」 | `scene` 预设（支持叠加微调） |
| **DaVinci Resolve** | `.drx` | 解析 XML 节点树中的主调节点基础色彩参数（Lift/Gamma/Gain 近似映射到阴影/中间调/高光色轮、Contrast/Pivot、Saturation、Temp/Tint），无法解析的复杂 OFX 节点在报告中明确提示“建议从达芬奇导出 `.cube` 以获 100% 精度” | `scene` 白盒预设（实验性） |
| **Capture One** | `.costyle` / `.copreset` | 解析 XML `<SL><E K="..." V="..."/></SL>`：映射 `Exposure`、`Contrast`、`Brightness`、`Saturation`、`WhiteBalanceTemperature/Tint`、`HighlightRecovery`、`ShadowRecovery`、`Clarity`、`Structure`、`Vignetting`、`Curve`、`ColorEditor`（基础色域映射至 8 色 HSL） | 纯 `scene` 白盒预设 |

### 4.3 像素蛋糕（PixCake）及其他封闭软件专项迁移方案（Phase 4）

| 迁移需求 | 合法落地方案 | 预期还原度与用户体验 |
| :--- | :--- | :--- |
| **① 流通色彩预设包** | 直接拖入像素蛋糕圈子流通的 `.xmp` / `.cube` 文件夹或 ZIP | 开箱即用，自动归入「场景预设」槽位，不覆盖人像参数 |
| **② 像素蛋糕私有色彩 / AI 色彩 1:1 搬家** | **Hald CLUT 标准色卡克隆**：<br>1. 桌面端点击「导出克隆色卡 PNG」（Level 6: `216×216` / Level 8: `512×512`）；<br>2. 用户将色卡拖入像素蛋糕（或美图云修/醒图）套用目标色彩预设并无压缩导出；<br>3. 拖回 Portrait Craft → 校验角标/防压缩抖动 → 数学反算 `33³` 或 `64³` 高精度 3D LUT | 色彩、色调映射、胶片感、肤色倾向还原度 **≈ 99%**（对依赖画面空间位置的暗角/局部压暗会在提示中说明） |
| **③ 让搬来的 LUT“变白盒、能手调”** | **LUT 白盒参数拆解器（`lut_decompose.py`）**：<br>对 3D LUT 采样点执行分层优化拟合（白平衡 + 曝光/对比 + RGB 曲线 + 8 色 HSL + 三向色轮），再把 `原 LUT ∘ 白盒逆变换` 存为轻残差 LUT（可独立开关/调强度） | 套用后右侧真实滑块直接显示对应数值，可自由微调肤色橙、天空蓝、反差等，彻底告别“黑盒调不动” |
| **④ 像素蛋糕人物精修预设搬家（路径 A）** | **「原图 + 像素蛋糕成片」双图反推引擎**：<br>自动对齐两张图的人脸 478 关键点与皮肤掩码，计算：<br>- 皮肤高频能量衰减比 → 推算 `skin_smoothing` / `neutral_gray` / `preserve_texture`；<br>- 皮肤区 $\Delta L^*, \Delta \text{ITA}^\circ, \Delta a^*, \Delta b^*$ 与方差收敛比 → 推算 `skin_whitening` / `skin_tone_unify` / `warmth_shift`；<br>- 眼袋/法令纹/唇部局部对比与色度差 → 推算 `eye_bag_removal` / `nasolabial_fold` / `lip_color`；<br>- 关键点几何比例差（下颌宽、眼高、鼻翼宽、微笑角）→ 推算 `FACE_GEOMETRY_FIELDS` | 10 秒内生成一套高相似度且**全部为真实可调滑块**的 Portrait Craft 人物预设草稿，自动在画布实时对比原图与目标成片，用户按需微调保存 |
| **⑤ 像素蛋糕人物预设搬家（路径 B）** | **参数面板截图识别导入**：<br>用户截取像素蛋糕右侧人像滑块面板 → 本地轻量 OCR / 视觉识别提取「中文项名 + 数值(0–100)」→ 通过开放可维护的映射表（`pixcake_param_map.json`，含非线性曲线校准系数）一键填入人物预设草稿并展示对照核验表 | 无需准备双图即可批量抄录自己长期沉淀的商业人像配方，映射表开放给社区共同校准 |

---

## 五、开放社区预设生态闭环（Phase 3）

依托现有 [官网预设模块](../website/src/data/presets.ts) 的零运维 GitHub 社区广场，将其演进为双向互通的开放生态：

1. **分享协议升级：`PC2-`（严格向下兼容 `PC1-`）**
   - 格式：`PC2-<base64url(zlib_deflate(compact_json))>`，压缩后体积较 `PC1-` 缩小约 40%–60%，可轻松放进 URL、二维码、小红书/微信文案。
   - 携带 `kind`、`scopes`、`role_profiles`、作者署名与精简白盒参数；包含自定义 `.cube` LUT 的预设则通过 `.pcpack.zip` 或社区索引中的托管直链分发。
2. **桌面端内置「社区预设广场」**
   - 工作台预设区新增「社区广场」标签页，直接拉取官方社区索引与用户自定义的第三方订阅源（JSON Feed）。
   - **免安装实时试看**：点击广场卡片，直接用你当前画布里打开的照片预览套用效果（人物卡片套到人物槽位试看，场景卡片套到场景槽位试看）；满意点「安装」，立即写入本地开放库。
   - **一键脱敏发布**：在「我的预设」右键点击「分享到社区」，自动生成 `PC2-` 分享码、剥离本机路径/手工画笔、自动打开预填好的社区投稿页（支持附带前后对比预览图）。
3. **跨端一键安装协议（Tauri v2 Deep Link）**
   - 在 `apps/desktop/src-tauri` 接入 `tauri-plugin-deep-link` 并注册协议 **`portraitcraft://`**。
   - 官网广场及分享链接提供按钮：`portraitcraft://preset/install?code=PC2-...` 或 `portraitcraft://preset/install?url=https://.../*.pcpreset`。
   - 点击直接唤起已安装的 Portrait Craft 桌面端，弹出安全预览确认框（展示预设名、来源、类型、将改动的板块列表、是否含外部 LUT），确认后一键入库并自动套用到对应槽位。
4. **去中心化第三方预设源（Open Feeds）**
   - 定义极简开放 `feed.json` 规范（含频道名、简介、预设条目列表与 SHA-256 校验和）。任何摄影师、工作室或自媒体博主只要把自己的 `.pcpreset` 和 `feed.json` 托管在 GitHub Pages / OSS / 个人网站，其他用户贴入频道 URL 即可在桌面端直接订阅更新。

---

## 六、内置官方预设矩阵扩容计划（Phase 1 交付）

借助「10 人物 × 15 场景 = **150 种开箱商业组合**」的乘法结构，彻底解决当前预设少的问题。所有内置预设均为 **100% 白盒参数**，绝无黑盒锁死：

### 6.1 内置人物预设（10 套，`kind: "portrait"`）
1. **原生质感（Natural Raw）**：极轻瑕疵清理，96% 毛孔保留，零美型，适合纪实/街拍。
2. **自然居家（Family Warm）**：柔和提亮暗沉、保真肤质，适合家庭日常与亲子合影。
3. **幼童柔护（Child Safe）**：强制护童锁，仅做轻度匀肤与飞散碎发整理，绝对禁止液化美型。
4. **影棚高定（Studio Editorial）**：中性灰匀肤 + 控油去反光 + 自然下颌流畅，适合棚拍肖像。
5. **商业旗舰（Commercial Glamour）**：全身肤色统一 + 高保真中性灰 + 立体妆容 + 柔和脸型与眼神光。
6. **清透白皙（Porcelain Glow）**：冷白通透肤调、强化泪沟与黑眼圈淡化，适合室内写真。
7. **新娘高定（Bridal Radiance）**：重点加强全身肤色衔接、腋下暗沉清理、礼服祛褶、颈纹淡化与水光肌。
8. **男士质感（Male Sculpt）**：保留原生肤质与胡茬纹理、强化五官立体与控油，零女妆零过度磨皮。
9. **长辈自然（Senior Grace）**：保留自然岁月神态，仅做适度提气色、柔化硬阴影与祛泛红。
10. **证件精修（ID Clean）**：对称微调（高低眉/大小眼/歪头矫正）、碎发清理、干净通透、严守真实辨识度。

### 6.2 内置场景 / 色彩预设（15 套，`kind: "scene"`）
1. **标准直出（Neutral Base）**：零偏色中性基准（用于快速清空场景槽位）。
2. **影棚高级灰（Studio Grey）**：干净中性冷灰背景净化、柔和主体补光、立体反差。
3. **纯白高调（High-Key Pure）**：明亮通透、压低阴影沉重感、洁净白背景氛围。
4. **暖阳逆光（Golden Backlit）**：压回高光、提亮主体暗部、暖金夕阳重打光与温润色温。
5. **日系清透（Japanese Airy）**：低对比高明度、青蓝通透阴影、轻柔粉白肤色氛围。
6. **富士青绿（Fuji Classic Chrome）**：经典低饱和绿调、硬朗胶片暗部与轻颗粒感。
7. **柯达暖金（Kodak Portra Warm）**：温润黄绿高光、饱满健康肤色红润度、电影暖调。
8. **婚礼森系（Forest Wedding）**：柔和青绿草木 HSL、干净纯净白纱高光、温柔奶油影调。
9. **奶油法式（Creamy French）**：低反差柔焦高光、暖杏米色调、优雅松弛室内氛围。
10. **复古港风（Retro HK Film）**：青绿暗部 + 暖红高光撞色、胶片颗粒、轻暗角。
11. **清冷氛围（Cool Editorial）**：收低背景饱和度、冷蓝青色域偏移、高冷时尚杂志感。
12. **夜景霓虹（Night Neon）**：压制背景杂光高光、青橙/品红冷暖分离色轮、主体柔光提亮。
13. **中式古风（Oriental Ink）**：低饱和青黛墨韵、柔和柔光肤质、古典沉静影调。
14. **情绪黑白（Monochrome Film）**：经典胶片黑白明度通道混合、强烈光影层次与银盐颗粒。
15. **通透鲜活（Vivid Travel）**：强化通透度、清晰层次与健康明快色彩，适合旅拍外景。

### 6.3 内置推荐组合预设（6 套，`kind: "combo"`）
对应影楼高频一键场景：`商业棚拍旗舰`、`婚礼外景森系`、`夕阳逆光写真`、`日系清透少女`、`家庭亲子柔护`、`标准证件照`。

---

## 七、分期实施路线图与验收标准（DoD）

### Phase 1：开放式槽位预设底座 + 白盒微调 + 内置扩容（优先级：P0）
**目标**：彻底解决“预设少、不能叠加、本地存不下”三大核心痛点，搭建稳定、开放的 Schema v2 地基。

- **后端改动**：
  - 新增 `backend/src/portrait_craft/core/preset_v2.py`：定义 `PresetV2`、`PresetScope`、`RoleProfileConfig`、完整参数域映射表与合成/校验逻辑。
  - 新增 `backend/src/portrait_craft/core/preset_library.py`：本地托管开放目录读写、增量索引、原子写、`.pcpack.zip` 导入导出、与 `LutLibrary` 联动。
  - 新增 `backend/src/portrait_craft/core/builtin_presets_v2.py`：落地 10 人物 + 15 场景 + 6 组合内置白盒预设（保留旧 `BUILTIN_PRESETS` 8 项别名映射兼容旧 CLI/API）。
  - 扩展 `backend/src/portrait_craft/api/app.py`：实现 `/api/presets/v2/*` 全套 CRUD、旧版迁移与实时缩略图渲染接口。
- **前端改动**：
  - 新增 `apps/desktop/src/services/presetStack.ts`：实现正交双槽位引擎、强度插值公式、手工增量反算与 `Ctrl+Z` 历史栈集成。
  - 重构工作台预设面板（`EditWorkbench.tsx` + `PresetLibrary.tsx`）：升级为**人物预设槽位 + 场景/色彩槽位 + 一键组合**结构，配各自强度滑块、`已微调` 提示、一键开关与复位。
  - 升级保存预设弹框：支持选择保存类型（人物/场景/组合/微调）与自由勾选保存板块（自动高亮相对默认有变动的板块）。
  - 升级现有 `xmpPresetImporter.ts`：导入 `.xmp` 时直接保存为纯 `scene` 槽位预设，绝不触碰人物参数。
  - 实现启动自动无感迁移旧 `localStorage` 预设。
- **Phase 1 验收标准（DoD）**：
  - [x] 切换人物预设不改变任何场景/色彩滑块；切换场景预设不改变任何人像精修滑块。
  - [x] 套用任意场景/人物预设后，右侧对应真实滑块立即变化；手动修改某滑块后再拉槽位强度，手工增量不被覆盖。
  - [x] 10 人物 + 15 场景 + 6 组合内置预设全部通过实图缩略图渲染与护童锁回归单测。
  - [x] 旧版 `portrait-craft.preset-library` v1 JSON、旧 `PC1-` 分享码及 CLI/经典 16 套预设 100% 向后兼容。
  - [x] 单测覆盖 `presetStack` 数学合成、边界钳制、撤销重做、目录安全校验与护童约束。

---

### Phase 2：商业软件原生预设无缝导入矩阵（优先级：P1）
**目标**：打通 Lightroom / ACR、Photoshop、DaVinci Resolve、Capture One 主流商业格式，支持单文件与整文件夹/ZIP 批量拖拽导入。

- **后端 / 前端改动**：
  - 新增 `backend/src/portrait_craft/importers/` 插件化模块：
    - `registry.py`（格式嗅探 + 统一映射报告结构）
    - `lightroom.py`（统一 `.xmp` + 安全 `.lrtemplate` Lua 词法解析 + 手机 LR `.dng` 内嵌 XMP 提取）
    - `photoshop.py`（`.acv` / `.amp` 二进制曲线解析与 PCHIP 重采样）
    - `lut_formats.py`（扩展 `.cube` 1D+3D 兼容、`.3dl`、`.look` 解析并封装为一等公民 `scene` 预设）
    - `capture_one.py`（`.costyle` / `.copreset` XML 映射器）
    - `davinci.py`（`.drx` 基础调色节点 XML 实验性提取）
  - 桌面端预设库支持拖拽任意文件夹 / `.zip` 批量导入，并展示清晰的**导入结果与字段映射诊断面板**。
- **Phase 2 验收标准（DoD）**：
  - [x] 每种目标格式具备至少 3 个真实样本 fixtures 与自动化单测，解析错误具备友好中文提示且不崩溃。
  - [x] `.lrtemplate` / `.xmp` / `.dng` / `.costyle` / `.acv` 导入后全部为白盒真实滑块，套用即可继续手工微调。
  - [x] `.cube` / `.3dl` / `.look` 导入后直接以场景预设卡片呈现，可与人物预设无缝叠加并保留白盒滑块可用。
  - [x] 安全性验证：所有 XML 解析防 XXE，Lua 解析无代码执行，ZIP 解包防路径穿越与 Zip Bomb（单包体积与条目上限限制）。

---

### Phase 3：开放预设社区生态闭环（优先级：P1）
**目标**：把官网广场、桌面端工作台与第三方创作者连接成真正开放的预设分享网络。

- **协议与官网改动**：
  - 定义 `PC2-` 分享码编解码器（后端、桌面端、[官网分享码模块](../website/src/data/shareCodeV2.ts) 三端共用同一规范），向下兼容 `PC1-`。
  - 升级[官网应用入口](../website/src/App.tsx) 与 `website/index.html`：支持按 `人物 / 场景 / 组合` 分类筛选、查看预设包含的具体板块标签、下载 `.pcpreset`、以及新增「在桌面端一键安装」按钮（`portraitcraft://preset/install?...`）。
- **桌面端改动**：
  - Tauri v2 集成 `tauri-plugin-deep-link` 注册 `portraitcraft://` 协议与单实例唤起转发。
  - 工作台新增「社区广场」面板：直连官方社区源 + 支持添加第三方 `feed.json` 订阅源；支持对当前编辑照片**免安装实时试看**、一键安装到对应槽位、一键脱敏投稿发布。
- **Phase 3 验收标准（DoD）**：
  - [x] 浏览器点击官网「一键安装到桌面端」→ 触发 `portraitcraft://preset/install?...` 并由 Tauri v2 单实例/深度链接转发弹出安全预览确认框完成入库。
  - [x] 桌面端内浏览广场预设，支持按人物/场景/组合免安装试看当前照片效果，取消试看零污染完整复原原配方。
  - [x] 添加自定义第三方 `feed.json` 后可正常加载与安装，离线或断网时优雅降级使用本地缓存不卡顿。
  - [x] 所有社区导入项经过与本地同等级的 Schema 校验、护童校验、SHA-256 校验、反 SSRF 与本地路径剥离检查。

---

### Phase 4：像素蛋糕 & 封闭商业软件“全能迁移引擎”（优先级：P2 专项攻坚）
**目标**：以 100% 合法合规的数学与视觉技术，攻克像素蛋糕（及美图云修/醒图等封闭软件）的色彩与人像预设迁移难题，并把黑盒还原为可微调白盒。

- **后端算法模块（`backend/src/portrait_craft/migration/`）**：
  - `hald_clut.py`：生成带定位角标的 Level 6 / Level 8 标准 Hald CLUT PNG，以及抗压缩抖动的 3D LUT 反算器。
  - `lut_decompose.py`：3D LUT 白盒拆解优化器（分层拟合白平衡/曝光/对比/RGB 曲线/8色 HSL/三向色轮 + 输出轻量化残差 LUT，返回拟合 $R^2$ 与 $\Delta E_{2000}$ 误差评估）。
  - `pair_infer.py`：基于同一张照片的「原图 + 像素蛋糕成片」双图反推器：
    - 色彩通道：估算全局与主体/背景色彩预设；
    - 人物通道：利用 478 人脸关键点与皮肤掩码，反推磨皮/美白/祛纹/五官形变等人物预设参数。
  - `panel_ocr.py` + `pixcake_param_map.json`：人像参数面板截图识别与开放校准映射表。
- **桌面端迁移向导 UI（「迁移其他软件预设」入口）**：
  - 向导标签 1：**色卡 1:1 克隆色彩**（三步引导：导出色卡 → 外部软件套色导出 → 拖回一键生成并可选“白盒拆解为可调滑块”）。
  - 向导标签 2：**双图样片反推人物/色彩**（拖入原图与成片 → 自动生成草稿并双屏对比拟合结果 → 支持继续微调后保存）。
  - 向导标签 3：**参数截图一键映射**（拖入像素蛋糕滑块截图 → 展示识别映射核对表 → 一键入库为人物预设）。
- **Phase 4 验收标准（DoD）**：
  - [x] Hald CLUT 往返测试：用已知标准色彩变换处理色卡后提取，复原结果在 24 色卡上的平均 $\Delta E_{2000} < 1.0$。
  - [x] LUT 白盒拆解测试：拆解后的「白盒滑块 + 轻残差 LUT」还原精度接近原 LUT，且关闭残差 LUT 仅保留白盒滑块仍保留核心影调与色调倾向，所有滑块可自由二次精调。
  - [x] 双图反推测试：对内部合成的已知人像精修参数前后图做回归验证，磨皮/美白/关键美型方向的反推趋势正确且受护童边界约束。
  - [x] 截图映射表以明文 JSON 维护，支持社区 PR 持续扩充校准更多商业软件参数名称。

---

## 八、关键风险与应对预案

| 风险点 | 影响 | 预案与约束 |
| :--- | :--- | :--- |
| **双槽位合成与现有单预设渲染耦合** | 后端 `EditPreviewRequest` 与批处理接口改动过大易引入回归 | 槽位叠加与手工增量合成在前端/服务层收敛为标准真实 `WorkbenchRecipe` 再送往后端渲染，**后端核心渲染管线与批量导出零破坏兼容**。 |
| **不同商业软件色彩科学差异（如 LR/C1 曝光曲线不同）** | 导入的 `.xmp`/`.costyle` 与原软件视觉上存在细微影调偏差 | 建立统一映射校准基准集（5 组标准人像图交叉对比）；在导入诊断中诚实标注近似项，并因为落地为白盒滑块，用户 2 秒内可自行微调到位。 |
| **LUT 白盒拆解过拟合或曲线震荡** | 拆出来的滑块数值极端难调 | 优化器加入正则化约束（平滑曲线、限制单通道 HSL 极端跳变），把极端非线性部分留给轻残差 LUT，确保拆解出的滑块“人类可读、自然好调”。 |
| **外部/社区预设包安全隐患** | 恶意构造超大 JSON、Zip Bomb、XXE 或非法路径 | 全链路强制体积上限、Pydantic `extra="forbid"` 严格校验、`defusedxml` 解析 XML、拒绝执行脚本、`PathGuard` 路径隔离。 |

---

## 九、执行进度跟踪总表

| 阶段 | 核心主题 | 状态 | 备注 |
| :---: | :--- | :---: | :--- |
| **Phase 1** | 开放式槽位预设底座 + 白盒微调 + 内置 10×15 扩容 | ✅ 已完成 | 后端 v2 模型/目录库/API + 前端双槽位引擎与 UI 全量测试与生产构建通过 |
| **Phase 2** | 商业软件原生预设导入（LR / PS / 达芬奇 / C1） | ✅ 已完成 | 后端 `importers/` 全格式插件 + `/api/presets/v2/import` + 前端目录/ZIP 拖拽批量导入与诊断报告，全栈测试通过 |
| **Phase 3** | 开放社区闭环（`PC2-` / 端内广场 / 深度链接 / 第三方源） | ✅ 已完成 | 三端 `PC2-` 互通、Tauri v2 深度链接/单实例、官网广场 & `feed.json`、桌面端广场试看与安全确认框全栈通过 |
| **Phase 4** | 像素蛋糕与封闭软件迁移引擎（色卡 / 拆解 / 双图 / 截图） | ✅ 已完成 | 后端 `migration/` 引擎与 6 路由 + 桌面端三标签迁移向导与 LUT 白盒拆解，全栈回归与生产构建通过 |
