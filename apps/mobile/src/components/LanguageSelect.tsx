import { Languages } from "lucide-react";
import { setLanguage, t, useLanguage, useLocale, type Language } from "../i18n";

export function LanguageSelect() {
  const choice = useLanguage();
  useLocale();
  return (
    <label className="pc-language">
      <Languages size={17} aria-hidden="true" />
      <select
        aria-label={t("language.label")}
        value={choice}
        onChange={(event) => setLanguage(event.target.value as Language)}
      >
        <option value="system">{t("language.system")}</option>
        <option value="en" lang="en">English</option>
        <option value="zh-CN" lang="zh-CN">简体中文</option>
        <option value="ja" lang="ja">日本語</option>
      </select>
    </label>
  );
}
