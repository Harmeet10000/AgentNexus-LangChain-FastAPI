import type { Config } from "tailwindcss";
import forms from "@tailwindcss/forms";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#f5f4f0",
        ink: "#1e2a2c",
        muted: "#667475",
        line: "#d9dfdb",
        forest: "#245c4a",
        mint: "#dcebe3",
        amber: "#94631f",
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        display: ["Georgia", "ui-serif", "serif"],
      },
      boxShadow: {
        panel: "0 12px 32px rgba(24, 46, 39, 0.07)",
      },
    },
  },
  plugins: [forms],
} satisfies Config;
