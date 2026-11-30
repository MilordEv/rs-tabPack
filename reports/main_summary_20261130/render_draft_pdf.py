"""Render the reviewed Markdown as a readable PDF draft, not an MLRC submission."""
from pathlib import Path
import re
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

OUT = Path(__file__).resolve().parent
for name,filename in [('Arial','Arial.ttf'),('Arial-Bold','Arial Bold.ttf'),('Arial-Italic','Arial Italic.ttf')]:
    pdfmetrics.registerFont(TTFont(name, '/System/Library/Fonts/Supplemental/'+filename))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial-Italic',boldItalic='Arial-Bold')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyDraft',fontName='Arial',fontSize=10,leading=12.3,spaceAfter=5))
styles.add(ParagraphStyle(name='TableDraft',fontName='Arial',fontSize=8.6,leading=10.4,spaceAfter=0))
styles.add(ParagraphStyle(name='H1Draft',fontName='Arial-Bold',fontSize=17,leading=20,spaceAfter=10))
styles.add(ParagraphStyle(name='H2Draft',fontName='Arial-Bold',fontSize=12,leading=15,spaceBefore=8,spaceAfter=5,keepWithNext=True))
styles.add(ParagraphStyle(name='H3Draft',fontName='Arial-Bold',fontSize=10.5,leading=13,spaceBefore=6,spaceAfter=3,keepWithNext=True))
styles.add(ParagraphStyle(name='CaptionDraft',fontName='Arial-Italic',fontSize=9,leading=11,spaceAfter=6))

def inline(text):
    text=escape(text.strip()).replace('−','-').replace('→',' to ').replace('–','-').replace('—','-')
    text=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'<a href="\2" color="#173f67">\1</a>',text)
    text=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',text)
    text=re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)',r'<i>\1</i>',text)
    text=re.sub(r'`([^`]+)`',r'\1',text)
    return text

source=(OUT/'final_report_draft.md').read_text().splitlines()
body=[]; i=0
while i<len(source):
    line=source[i].strip()
    if not line: i+=1;continue
    if line.startswith('|'):
        table=[]
        while i<len(source) and source[i].strip().startswith('|'):
            cells=[c.strip() for c in source[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?',c) for c in cells):
                table.append([Paragraph(inline(c),styles['TableDraft']) for c in cells])
            i+=1
        n=len(table[0]);width=515.28
        if n==6: widths=[70,45,120,95,75,110.28]
        elif n==5: widths=[105,140,85,85,100.28]
        elif n==4: widths=[95,140,150,130.28]
        elif n==3: widths=[130,190,195.28]
        else: widths=[width/n]*n
        t=Table(table,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9eef3')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#6d8296')),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#cbd5df')),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
        body.extend([t,Spacer(1,7)]);continue
    if line.startswith('!['):
        match = re.fullmatch(r'!\[[^\]]*\]\(([^)]+)\)', line)
        if match is None:
            raise ValueError(f'Unsupported Markdown image: {line}')
        image_path = (OUT / match.group(1)).resolve()
        if not image_path.is_relative_to(OUT) or not image_path.is_file():
            raise ValueError(f'Expected a local report image: {image_path}')
        figure = Image(str(image_path))
        scale = min(440 / figure.imageWidth, 300 / figure.imageHeight)
        figure.drawWidth = figure.imageWidth * scale
        figure.drawHeight = figure.imageHeight * scale
        items=[figure]
        i+=1
        while i<len(source) and not source[i].strip(): i+=1
        if i<len(source) and source[i].strip().startswith('*Figure'):
            items.append(Paragraph(inline(source[i]),styles['CaptionDraft']))
            i+=1
        body.append(KeepTogether(items));continue
    level=0
    if line.startswith('# '):level=1
    elif line.startswith('## '):level=2
    elif line.startswith('### '):level=3
    if level:
        body.append(Paragraph(inline(line[level+1:]),styles[f'H{level}Draft']));i+=1;continue
    paragraph=[line];i+=1
    while i<len(source) and source[i].strip() and not source[i].startswith(('#','|','![','- ')) and not re.match(r'^\d+\. ',source[i]):
        paragraph.append(source[i].strip());i+=1
    text=' '.join(paragraph)
    body.append(Paragraph(inline(text),styles['CaptionDraft'] if text.startswith('*Figure') else styles['BodyDraft']))

def footer(canvas,doc):
    canvas.setFont('Arial',8)
    canvas.setFillColor(colors.HexColor('#526475'))
    canvas.drawString(40,24,'Working draft - 30 November 2026 - not final MLRC formatting')
    canvas.drawRightString(A4[0]-40,24,str(doc.page))

doc=SimpleDocTemplate(str(OUT/'final_report_draft.pdf'),pagesize=A4,rightMargin=40,leftMargin=40,topMargin=34,bottomMargin=38,title='TabPack reduced-scale reproduction - reviewed draft',author='Alexander Mandrov and Ivan Tsarikov')
doc.build(body,onFirstPage=footer,onLaterPages=footer)
print(OUT/'final_report_draft.pdf')
