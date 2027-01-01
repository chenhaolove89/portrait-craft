English | [简体中文](#简体中文) | [日本語](#日本語)

# Contributing to Portrait Craft

We welcome reports, translations, documentation, presets and code in English, Simplified Chinese or Japanese. Follow the [code of conduct](CODE_OF_CONDUCT.md). For security concerns use [private reporting](SECURITY.md).

## Before opening a pull request

1. Search [existing issues](https://github.com/chenhaolove89/portrait-craft/issues) for your topic. For larger changes, describe the workflow and outcome you want in a [feature request](https://github.com/chenhaolove89/portrait-craft/issues/new?template=feature.yml).
2. Start a branch from `main`. Keep the change focused and preserve existing projects, presets, share codes and user-defined names.
3. Use the [setup instructions](README.md#develop-from-source). Run checks for the parts you changed. Include a regression test for a bug when possible.
4. [Open a pull request](https://github.com/chenhaolove89/portrait-craft/compare) against `main`. Describe what changed, list the commands you ran and mention any untested platforms. For visual changes include an authorized screenshot without personal data.

| Area | Checks from that directory |
| --- | --- |
| `website` | `npm ci`, `npm test`, `npm run build` |
| `website/worker` | `npm ci`, `npm run typecheck`. The feedback integration tests run in `website` with mocked services. |
| Desktop or mobile | Install dependencies and run the package’s type check, tests and build. See [desktop](README.md#desktop-and-tests) and [Android](apps/mobile/README.md). |
| `backend` | [Sync the environment and run Ruff and pytest](README.md#desktop-and-tests). |

## Translations and presets

For a [translation report](https://github.com/chenhaolove89/portrait-craft/issues/new?template=translation.yml), include the language, screen, current text and suggested wording. For website changes, update `website/src/i18n/en.ts`, `zh-CN.ts` and `ja.ts` together. Preserve named parameters such as `{name}`. Run `npm run check:i18n` and preview the three language paths.

[Share a preset](https://github.com/chenhaolove89/portrait-craft/issues/new?template=preset-share.yml) with a PC2 code. Only submit work you can distribute. Remove personal information from examples, logs and photos, including EXIF, private URLs and file paths. Respect the [code license](LICENSE) and [third-party terms](THIRD_PARTY_LICENSES.md).

## 简体中文

欢迎用中文、英文或日文[提交问题与建议](https://github.com/chenhaolove89/portrait-craft/issues/new/choose)。请遵守[行为准则](CODE_OF_CONDUCT.md#简体中文)，安全问题走[私下报告渠道](SECURITY.md#简体中文)。

从 `main` 新建分支，按[开发说明](README.zh-CN.md#源码开发)检查改动，向 `main` 提交 PR 并注明测试结果和未验证平台。翻译可[报告原文和建议](https://github.com/chenhaolove89/portrait-craft/issues/new?template=translation.yml)。修改官网时同步三语，保留占位符，在 `website` 执行 `npm test` 和 `npm run build`。请勿翻译用户命名、作者和分享码。[投稿预设](https://github.com/chenhaolove89/portrait-craft/issues/new?template=preset-share.yml)时只提供有权分发的素材，清除隐私信息。

## 日本語

日本語、英語、簡体字中国語で[不具合や要望を投稿](https://github.com/chenhaolove89/portrait-craft/issues/new/choose)できます。[行動規範](CODE_OF_CONDUCT.md#日本語)を守り、セキュリティの問題は[非公開でご連絡ください](SECURITY.md#日本語)。

`main` からブランチを作り、[開発手順](README.ja.md#ソースからの開発)に沿って変更箇所を確認し、結果と未確認の環境を記して `main` 宛てに PR を作成します。[翻訳の報告](https://github.com/chenhaolove89/portrait-craft/issues/new?template=translation.yml)には原文と提案を添えてください。サイトでは 3 言語を一緒に更新し、変数名を保って `website` で `npm test` と `npm run build` を実行します。利用者が付けた名前、作者名、共有コードは変更しないでください。[プリセットの投稿](https://github.com/chenhaolove89/portrait-craft/issues/new?template=preset-share.yml)には配布できる素材のみを使い、個人情報を除いてください。
