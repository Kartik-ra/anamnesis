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

export default defineConfig({
  plugins: [lan],
  build: { rollupOptions: { input: ['index.html', 'message.html', 'viewer-test.html'] } },
});
