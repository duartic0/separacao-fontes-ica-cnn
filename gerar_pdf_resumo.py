import markdown

with open("RESUMO_SASDR_PIT.md", "r", encoding="utf-8") as f:
    texto_md = f.read()

corpo_html = markdown.markdown(texto_md, extensions=["tables", "fenced_code"])

html = f"""<!DOCTYPE html>
<html lang="pt-br">
<head>
<meta charset="utf-8">
<title>Resumo: SA-SDR + PIT na separacao de fontes</title>
<style>
  @page {{ size: A4; margin: 2cm; }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 11pt;
    line-height: 1.5;
    color: #1a1a1a;
    max-width: 100%;
  }}
  h1 {{ font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 6px; }}
  h2 {{ font-size: 15pt; margin-top: 28px; border-bottom: 1px solid #ccc; padding-bottom: 4px; }}
  h3 {{ font-size: 12.5pt; margin-top: 20px; }}
  table {{
    border-collapse: collapse;
    width: 100%;
    margin: 12px 0 20px;
    font-size: 10pt;
  }}
  th, td {{
    border: 1px solid #999;
    padding: 6px 10px;
    text-align: left;
  }}
  th {{ background-color: #eee; font-weight: 600; }}
  code {{
    background-color: #f2f2f2;
    padding: 1px 5px;
    border-radius: 3px;
    font-family: "Consolas", monospace;
    font-size: 9.5pt;
  }}
  strong {{ color: #000; }}
  hr {{ border: none; border-top: 1px solid #ccc; margin: 24px 0; }}
</style>
</head>
<body>
{corpo_html}
</body>
</html>
"""

with open("resumo_sasdr_pit.html", "w", encoding="utf-8") as f:
    f.write(html)

print("HTML gerado: resumo_sasdr_pit.html")
