"""RAG总结.md -> HTML（带样式，供 Edge 打印 PDF）"""
import markdown

src = r"F:\project code\lujing\20261213\RAG总结.md"
out = r"F:\project code\lujing\20261213\RAG总结.html"

md_text = open(src, encoding="utf-8").read()
body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "codehilite"])

html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
  body {{
    font-family: "Microsoft YaHei", "SimSun", sans-serif;
    font-size: 13px;
    line-height: 1.75;
    color: #222;
    max-width: 760px;
    margin: 0 auto;
    padding: 24px;
  }}
  h1 {{ font-size: 22px; border-bottom: 2px solid #333; padding-bottom: 8px; }}
  h2 {{ font-size: 17px; margin-top: 22px; color: #1a4d8f; }}
  h3 {{ font-size: 14px; margin-top: 16px; }}
  code {{
    background: #f3f3f3;
    padding: 1px 4px;
    border-radius: 3px;
    font-family: Consolas, monospace;
    font-size: 12px;
  }}
  pre {{
    background: #f6f8fa;
    padding: 10px 12px;
    border-radius: 6px;
    overflow-x: auto;
    page-break-inside: avoid;
  }}
  pre code {{ background: none; padding: 0; }}
  table {{
    border-collapse: collapse;
    width: 100%;
    margin: 10px 0;
    font-size: 12px;
  }}
  th, td {{ border: 1px solid #ccc; padding: 6px 8px; text-align: left; }}
  th {{ background: #f0f4f8; }}
  img {{ max-width: 100%; display: block; margin: 12px auto; page-break-inside: avoid; }}
  ul, ol {{ padding-left: 22px; }}
  blockquote {{ border-left: 3px solid #ccc; margin: 8px 0; padding-left: 12px; color: #555; }}
</style>
</head>
<body>
{body}
</body>
</html>"""

open(out, "w", encoding="utf-8").write(html)
print("html written:", out)
