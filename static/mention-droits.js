// Mention de droits d'auteur dans la langue de la page.
// L'élément <p class="mention-droits" data-titulaire="2026 Joël Sandé"> est réécrit
// selon <html lang="...">, et suit chaque changement de langue.
(function () {
  var TEXTES = {
    fr: "© {t}. Tous droits réservés. Toute reproduction ou copie du site, de son contenu ou de son code, même partielle, est interdite sans autorisation écrite.",
    en: "© {t}. All rights reserved. Any reproduction or copying of this site, its content or its code, in whole or in part, is prohibited without written permission.",
    es: "© {t}. Todos los derechos reservados. Queda prohibida la reproducción o copia de este sitio, de su contenido o de su código, total o parcial, sin autorización por escrito.",
    de: "© {t}. Alle Rechte vorbehalten. Jede vollständige oder teilweise Vervielfältigung oder Kopie dieser Website, ihrer Inhalte oder ihres Codes ist ohne schriftliche Genehmigung untersagt.",
    it: "© {t}. Tutti i diritti riservati. È vietata la riproduzione o la copia, anche parziale, di questo sito, dei suoi contenuti o del suo codice senza autorizzazione scritta.",
    ar: "© {t}. جميع الحقوق محفوظة. يُمنع نسخ هذا الموقع أو محتواه أو شفرته البرمجية أو إعادة إنتاجها، كليًا أو جزئيًا، دون إذن كتابي.",
    zh: "© {t}。版权所有。未经书面许可，禁止全部或部分复制、转载本网站及其内容或代码。"
  };
  var COURRIEL = "oremi.joel@gmail.com";
  var CONTACT = {"fr": "Demandes d'autorisation :", "en": "Permission requests:", "es": "Solicitudes de autorización:", "de": "Genehmigungsanfragen:", "it": "Richieste di autorizzazione:", "ar": "طلبات الإذن:", "zh": "授权申请："};
  function appliquer() {
    var lang = (document.documentElement.lang || "fr").slice(0, 2).toLowerCase();
    var modele = TEXTES[lang] || TEXTES.fr;
    var els = document.querySelectorAll(".mention-droits[data-titulaire]");
    for (var i = 0; i < els.length; i++) {
      els[i].textContent = modele.replace("{t}", els[i].getAttribute("data-titulaire")) + " " + (CONTACT[lang] || CONTACT.fr) + " ";
      var a = document.createElement("a"); a.href = "mailto:" + COURRIEL; a.textContent = COURRIEL; els[i].appendChild(a);
    }
  }
  appliquer();
  new MutationObserver(appliquer).observe(document.documentElement, { attributes: true, attributeFilter: ["lang"] });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", appliquer);
})();
