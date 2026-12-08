import "./globals.css";
import type { ReactNode } from "react";

export const metadata = {
  title: "DejaRAG trace",
  description: "Plan diff and evidence inspection for DejaRAG sessions",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
