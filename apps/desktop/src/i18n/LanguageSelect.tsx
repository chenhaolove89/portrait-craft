import { type Language, setLanguage, tr, useLanguage } from "./index";

export function LanguageSelect() {
  const language = useLanguage();
  return (
    <select className="language-select" aria-label={tr("settings.language")} value={language}
      onChange={(event) => setLanguage(event.target.value as Language)}>
      <option value="system">{tr("settings.system")}</option>
      <option value="en" lang="en">English</option>
      <option value="zh-CN" lang="zh-CN">简体中文</option>
      <option value="ja" lang="ja">日本語</option>
    </select>
  );
}
