import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Dev: the robot API (controller/server.py, port 8080) and the map laptop (lidar_map.py --port 8081) through this server.
// base './': dist/ works under controller/server.py's /dash/.
export default defineConfig({
  base: './',
  plugins: [react()],
  server: {
    proxy: {
      '^/(state|action|cmd|autonomy|lidar|camera\\.mjpg)': 'http://localhost:8080',
      '/map': { target: 'http://localhost:8081', rewrite: (p) => p.replace(/^\/map/, '') },
    },
  },
});
