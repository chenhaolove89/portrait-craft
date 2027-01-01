import { useEffect, useRef, useState } from "react";
import { Languages } from "lucide-react";
import { COPY, LANGUAGES, LOCALES, languageHref, rememberLanguage, type Lang } from "../i18n";

export function LanguageMenu({ lang }: { lang: Lang }) {
  const menu = useRef<HTMLDetailsElement>(null);
  const [hash, setHash] = useState(window.location.hash);

  useEffect(() => {
    const update = () => setHash(window.location.hash);
    const dismiss = (event: Event) => {
      if (menu.current && !menu.current.contains(event.target as Node)) menu.current.open = false;
    };
    window.addEventListener("hashchange", update);
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("focusin", dismiss);
    return () => {
      window.removeEventListener("hashchange", update);
      document.removeEventListener("pointerdown", dismiss);
      document.removeEventListener("focusin", dismiss);
    };
  }, []);

  return (
    <details
      className="language-menu"
      ref={menu}
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.currentTarget.open = false;
          event.currentTarget.querySelector("summary")?.focus();
        }
      }}
    >
      <summary className="nav-lang">
        <Languages size={15} aria-hidden="true" />
        <span className="visually-hidden">{COPY[lang].language} </span>
        {LOCALES[lang].label}
      </summary>
      <div className="language-options">
        {LANGUAGES.map((option) => (
          <a
            key={option}
            lang={option}
            hrefLang={option}
            translate="no"
            aria-current={option === lang ? "page" : undefined}
            href={languageHref(option, { search: window.location.search, hash })}
            onClick={() => rememberLanguage(option)}
          >
            {LOCALES[option].label}
          </a>
        ))}
      </div>
    </details>
  );
}
