// Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
import { defineConfig } from 'vite';

// "npm run share" serves the page on the local network, so a phone can open a message from its QR code.
const lan = {
  name: 'lan-address',
  configureServer(server) {
    server.middlewares.use('/lan.json', (_req, res) => {
      res.setHeader('Content-Type', 'application/json');
      res.end(JSON.stringify({ url: server.resolvedUrls?.network?.[0] || null }));
    });
  },
};

// Links to public files that Vite does not rewrite itself, for a site in a subfolder.
let base = '/';
const subfolder = {
  name: 'subfolder-links',
  configResolved(c) { base = c.base; },
  transformIndexHtml: { order: 'post', handler: (html) => html.replace(/(data-src|href)="\/(demo\/)/g, `$1="${base}$2`) },
};

// ANAMNESIS_BASE: where the built app will live, e.g. /anamnesis/live/ (default: the site root).
export default defineConfig({
  base: process.env.ANAMNESIS_BASE || '/',
  plugins: [lan, subfolder],
  build: { rollupOptions: { input: ['index.html', 'call.html', 'message.html', 'viewer-test.html'] } },
});
