module.exports = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        console: {
          bg: "#06111b",
          panel: "#0d1724",
          panelAlt: "#132133",
          border: "#213247",
          muted: "#8aa0b8",
          accent: "#38bdf8",
          warn: "#f59e0b",
          danger: "#f43f5e",
          success: "#22c55e"
        }
      },
      boxShadow: {
        console: "0 20px 50px rgba(2, 6, 23, 0.45)"
      },
      fontFamily: {
        sans: ["Space Grotesk", "system-ui", "sans-serif"]
      }
    }
  },
  plugins: []
};