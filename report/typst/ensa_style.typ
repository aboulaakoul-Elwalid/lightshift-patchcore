// ENSA report styling (same look as the OpenStack TP reports), adapted for the LightShift-PatchCore project report.

#let ensa-blue = rgb("#1e3a8a")
#let ensa-soft-blue = rgb("#eef3fb")
#let ensa-gray = rgb("#6b7280")
#let ensa-light-gray = rgb("#f5f6f8")
#let ensa-border = rgb("#c9ced8")

#let report-document(doc) = {
  set page(
    paper: "a4",
    margin: (top: 2cm, bottom: 1.8cm, left: 2cm, right: 2cm),
    header: context {
      if counter(page).get().first() > 1 {
        grid(
          columns: (1fr, 1fr),
          align(left)[#text(size: 8.5pt, fill: ensa-gray)[ENSA Berrechid · ISIBD]],
          align(right)[#text(size: 8.5pt, fill: ensa-gray)[LightShift-PatchCore]],
        )
      }
    },
    footer: context {
      if counter(page).get().first() > 1 {
        line(length: 100%, stroke: 0.5pt + ensa-border)
        grid(
          columns: (1fr, 1fr),
          align(left)[#text(size: 8.5pt, fill: ensa-gray)[Université Hassan 1er · ENSA Berrechid]],
          align(right)[#text(size: 8.5pt, fill: ensa-gray)[#counter(page).display("1")]],
        )
      }
    },
  )
  set text(font: "Libertinus Serif", size: 11pt, lang: "fr")
  set par(justify: true, leading: 0.72em)
  set heading(numbering: none)
  show heading.where(level: 1): it => block(
    width: 100%,
    fill: ensa-soft-blue,
    inset: (x: 0.45cm, y: 0.28cm),
    radius: 4pt,
    above: 1.2em,
    below: 0.7em,
  )[ #text(size: 16pt, weight: "bold", fill: ensa-blue)[#it.body] ]
  show heading.where(level: 2): it => block(
    width: 100%,
    stroke: (bottom: 1pt + ensa-border),
    above: 0.9em,
    below: 0.45em,
  )[ #text(size: 13pt, weight: "bold", fill: ensa-blue)[#it.body] ]
  show heading.where(level: 3): it => text(size: 11.5pt, weight: "bold", fill: ensa-blue)[#it.body]
  doc
}

#let code-block(body) = block(
  width: 100%,
  fill: ensa-light-gray,
  stroke: 0.6pt + ensa-border,
  radius: 4pt,
  inset: (x: 0.35cm, y: 0.25cm),
  breakable: true,
)[
  #set text(font: "DejaVu Sans Mono", size: 8.1pt, lang: "en")
  #body
]

#let result-box(title, body) = block(
  width: 100%,
  fill: rgb("#fbfcfe"),
  stroke: 0.8pt + ensa-border,
  radius: 4pt,
  inset: 0.35cm,
  above: 0.5em,
  below: 0.7em,
)[
  #text(weight: "bold", fill: ensa-blue)[#title]
  #v(0.12cm)
  #body
]

#let cover(work-type, filiere, module, title, subtitle, authors, supervisors, year) = [
  #page(header: none, footer: none)[
    #grid(
      columns: (1fr, 2fr, 1fr),
      gutter: 1cm,
      align(center)[#v(0.25cm); #image("media/logo_ensab.png", width: 3.7cm)],
      align(center)[
        #text(14pt, weight: "bold")[UNIVERSITE HASSAN 1er – SETTAT]
        #linebreak()
        #v(0.12cm)
        #text(10.5pt)[École Nationale Des Sciences Appliquées Berrechid]
        #linebreak()
        #v(0.08cm)
        #text(9.5pt)[Département de mathématique et informatique]
      ],
      align(center)[#v(0.25cm); #image("media/uh1.png", height: 1.35cm)],
    )
    #v(1.2cm)
    #align(center)[
      #block(width: 100%, stroke: 1.5pt + gray, radius: 7pt, inset: 0.8cm)[
        #text(21pt, weight: "bold")[#work-type]
        #linebreak()
        #v(0.18cm)
        #text(13.5pt)[#filiere]
        #linebreak()
        #v(0.12cm)
        #text(11pt, style: "italic", fill: ensa-gray)[#module]
      ]
      #v(0.9cm)
      #block(width: 100%, stroke: 2.5pt + black, radius: 7pt, inset: (x: 0.75cm, y: 0.65cm))[
        #text(18pt, weight: "bold")[#title]
        #linebreak()
        #v(0.25cm)
        #text(12pt, style: "italic", fill: ensa-gray)[#subtitle]
      ]
    ]
    #v(1.0cm)
    #align(center)[
      #block(width: 92%, stroke: 0.7pt + ensa-border, fill: white, radius: 9pt, inset: 0.8cm)[
        #grid(
          columns: (1fr, 1fr),
          gutter: 1.2cm,
          align(center)[
            #text(12.5pt, weight: "bold")[Réalisé par]
            #v(0.2cm)
            #for a in authors [#text(12pt)[#a] #linebreak()]
          ],
          align(center)[
            #text(12.5pt, weight: "bold")[Encadrement]
            #v(0.2cm)
            #for s in supervisors [#text(11.5pt)[#s] #linebreak()]
          ],
        )
      ]
    ]
    #v(0.7cm)
    #line(length: 100%, stroke: 2pt + black)
    #align(center)[
      #v(0.25cm)
      #text(11pt)[Année Universitaire : #year]
    ]
  ]
]

#let toc() = [
  #pagebreak()
  #align(center)[#text(23pt, weight: "bold")[Table des matières]]
  #v(1cm)
  #outline(title: none, depth: 2, indent: auto)
]

#let figure-caption(body) = text(size: 9.5pt, style: "italic", fill: ensa-gray)[#body]

#let styled-table(cols, header, rows, text-cols: false, ..args) = table(
  columns: cols,
  inset: 4.5pt,
  stroke: 0.5pt + ensa-border,
  fill: (_, row) => if row == 0 { ensa-soft-blue } else if calc.odd(row) { white } else { rgb("#fafbfd") },
  align: (x, _) => if text-cols or x == 0 { left } else { right },
  ..args,
  ..header.map(h => text(weight: "bold", size: 8.6pt, fill: ensa-blue)[#h]),
  ..rows.flatten().map(c => text(size: 8.6pt)[#c]),
)
