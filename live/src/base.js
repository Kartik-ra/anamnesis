// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
// Address of a file in public/, whether the app sits at the root or in a subfolder of a site.
export const asset = (path) => (import.meta.env?.BASE_URL ?? '/') + path;
