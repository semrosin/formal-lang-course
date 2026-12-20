// Оформление по https://github.com/spbu-se/report_presentation_template
#let results = json("report.json")
#let red = rgb("#a60000")
#let title-red = rgb("#ce0000")
#let blank = box(width: 1.65em, stroke: (bottom: 0.6pt + gray))[]
#let value(x) = if results.ready { str(x) } else { blank }
#set document(title: "Сравнение алгоритмов регулярной достижимости в графах", author: "Семён Росин")
#set text(font: ("CMU Sans Serif", "Calibri", "Arial", "Liberation Sans"), size: 12pt, lang: "ru", fill: black)
#set par(leading: 0.48em)
#set list(marker: text(fill: rgb("#23278b"))[•], indent: 0.8em, body-indent: 0.5em, spacing: 0.72em)
#let foot = context {
  set text(size: 6.7pt, weight: "bold", fill: red)
  grid(columns: (1fr, 1fr, 1fr),
    block(width: 100%, height: 9pt, fill: red, align(center+horizon, text(white)[Семён Росин (СПбГУ)])),
    block(width: 100%, height: 9pt, fill: rgb("#ececec"), align(center+horizon)[Регулярная достижимость]),
    block(width: 100%, height: 9pt, fill: rgb("#d9d9d9"), inset: (right: 6pt),
      align(right+horizon)[#counter(page).display("1 / 1", both: true)]))
}
#set page(width: 12.8cm, height: 9.6cm, margin: 0pt)
#let slide(title, body) = page[
  #block(width: 100%, height: 28pt, fill: rgb("#f2f2f2"), inset: (left: 9pt))[
    #align(horizon)[#text(size: 15pt, fill: title-red)[#title]]
  ]
  #place(bottom+left, foot)
  #place(top+left, dy: 28pt, block(width: 100%, height: 235pt, inset: (x: 14pt, y: 7pt), align(horizon, body)))
]
#let tab(cols, ..cells) = {
  set text(size: 10.7pt)
  table(columns: cols, stroke: none, inset: (x: 4pt, y: 4pt),
    align: (x, y) => if x == 0 { left } else { right },
    table.hline(stroke: 0.65pt), table.hline(y: 1, stroke: 0.4pt),
    ..cells, table.hline(stroke: 0.65pt))
}
#page[
  #set align(center)
  #place(top+left, dx: 11pt, dy: 3pt, image("SPbGU_Logo.png", width: 39pt))
  #v(17pt)
  #text(size: 8.5pt)[Санкт-Петербургский государственный университет \
    Кафедра системного программирования]
  #v(16pt)
  #block(width: 94%, inset: (y: 8pt), stroke: (bottom: 0.8pt + rgb("#bbbbbb")))[
    #text(size: 16pt, fill: title-red)[Сравнение алгоритмов регулярной \
    достижимости в графах]
  ]
  #v(10pt)
  Семён Росин, группа Б72
  #v(1fr)
  #text(size: 10pt)[Курс «Формальные языки», задача 5]
  #v(22pt)
  #text(size: 8.5pt)[Санкт-Петербург \ 2026]
  #v(6pt)
]

#slide[Постановка задачи][
  Для каждого старта ищем вершины, до которых ведёт путь с метками, удовлетворяющими регулярному выражению.
  #v(9pt)
  *Цель работы* состоит в том, чтобы сравнить время выполнения такого запроса двумя алгоритмами.
  #v(6pt)
  - Какой формат разреженных матриц даёт наименьшее время для каждого алгоритма?
  - При каком числе стартовых вершин выгоднее вычислить ответ для всех пар и выбрать нужные строки?
]

#slide[Два алгоритма поиска путей][
  Оба алгоритма строят по регулярному выражению детерминированный конечный автомат.
  #v(9pt)
  *Поиск в ширину из нескольких вершин (MS-BFS)*
  - Каждому старту соответствует строка матрицы фронта.
  - На каждом шаге оставляем только новые пары вершины графа и состояния автомата для этого старта.
  #v(8pt)
  *Вычисление всех пар*
  - Строим произведение графа и автомата с помощью произведения Кронекера. Вычисляем транзитивное замыкание и выбираем строки заданных стартов.
]

#slide[Какие графы измерялись][
  #set text(size: 10pt)
  По одному графу из каждой категории FLPQ. На графах разного размера проверяем влияние числа строк матрицы и числа рёбер.
  #v(5pt)
  #set text(size: 9pt)
  #table(columns: (auto, 1fr, auto, auto), align: (left,left,right,right),
    inset: (x: 2pt, y: 2.8pt), stroke: none,
    table.hline(stroke: 0.65pt),
    [*Граф*],[*Категория*],[*Вершины*],[*Рёбра*],
    table.hline(stroke: 0.4pt),
    [scikit-learn],[Происхождение данных],[11 706],[35 836],
    [sunflow],[Ссылки в Java],[15 464],[15 957],
    [x264\_field\_sensitive\_alias],[Анализ полей],[18 051],[22 390],
    [xz],[Потоки данных],[30 492],[37 173],
    [unigraph\_2],[Белки UniProt],[36 468],[88 353],
    [enzyme],[RDF],[48 815],[86 543],
    [jiaozi],[Разрешение имён],[54 952],[46 322],
    [init],[Указатели в C],[2 446 224],[2 112 809],
    [yago2s],[Социальные сети],[25 314 540],[77 869 864],
    table.hline(stroke: 0.65pt))
]

#slide[Регулярные запросы][
  Выбираем частые метки, для которых есть пути из нескольких рёбер. Во всех запросах сохраняем исходную нумерацию вершин.
  #v(8pt)
  #set text(size: 11pt)
  #table(columns: (28pt, 66pt, 1fr), stroke: none, inset: (y: 4pt),
    table.hline(stroke: 0.65pt),
    [], [*Выражение*], [*Допустимый путь*],
    table.hline(stroke: 0.4pt),
    [Q1], [$a | b$], [Одно ребро с меткой $a$ или $b$],
    [Q2], [$(a | b) a$], [Два ребра, у второго метка $a$],
    [Q3], [$a a^*$], [Одно или несколько рёбер с меткой $a$],
    [Q4], [$(a | b) a^*$], [Первое ребро как в Q1, затем ноль или больше рёбер с меткой $a$],
    table.hline(stroke: 0.65pt))
  #v(5pt)
  В *yago2s* метка $a$ означает isLocatedIn, а $b$ означает wasBornIn. Запрос Q2 находит, например, страну, в которой расположен город рождения человека.
]

#slide[Методика эксперимента][
  #set text(size: 11pt)
  #if results.ready {results.hardware} else [Intel Core i5-11400H, 7,46 ГиБ ОЗУ, Linux]
  #v(6pt)
  - В SciPy используем один поток, в GraphBLAS до восьми.
  - Матрицы графа и автомат готовим заранее. Каждый вариант запускаем один раз для прогрева и 40 раз для замеров.
  - Сравниваем медианы времени. Если их 95%-е доверительные интервалы пересекаются, оставляем вопрос о преимуществе открытым.
  - Вне таймера сверяем каждый ответ с эталоном по всем парам вершин.
]

#let comparison(lib, desc) = slide([Форматы матриц в #lib], [
  #set text(size: 11pt)
  #desc
  #v(8pt)
  Для каждой задачи считаем, какой формат чаще выигрывал среди 36 сочетаний графа и запроса.
  #v(7pt)
  #let rows = if results.ready {results.counts.at(lib)} else {("Все пары","MS-BFS 1%","MS-BFS 100%").map(x => (x,"","",""))}
  #set text(size: 9.5pt)
  #table(columns:(auto,1fr,auto,auto),stroke:none,inset:(x:3pt,y:5pt),
    align:(left,left,right,right),
    table.hline(stroke:0.65pt),
    [*Задача*],[*Формат*],[*Побед*],[*Без лидера*],
    table.hline(stroke:0.4pt),
    ..rows.map(row => (row.first(),..row.slice(1).map(value))).flatten(),
    table.hline(stroke:0.65pt))
  #v(6pt)
  Для MS-BFS первым указываем формат графа, вторым формат фронта. Процент обозначает долю стартов среди всех вершин.
])

#comparison("SciPy", [CSR хранит матрицу по строкам, CSC по столбцам. Для MS-BFS проверяем все четыре сочетания. Время преобразования смешанных входов входит в замер.])
#comparison("GraphBLAS", [Кроме CSR и CSC проверяем HyperCSR и HyperCSC. Они хранят индексы только непустых строк или столбцов. Для MS-BFS получаем 16 сочетаний.])

#slide[Как выбираем два алгоритма для сравнения][
  Для каждого графа и запроса выбираем по одному варианту каждого алгоритма из обеих библиотек.
  #v(5pt)
  - Для всех пар берём вариант с наименьшей медианой времени вычисления полного ответа.
  - Для MS-BFS минимизируем среднее геометрическое медиан при 1% и 100% стартов.
  #v(8pt)
  Сохраняем выбранные форматы и библиотеки при всех размерах стартового множества. К времени расчёта всех пар прибавляем время выбора нужных строк.
]

#slide[Как число стартов влияет на время][
  #set text(size: 10.5pt)
  *xz, Q3.* Выбираем старты среди всех вершин. Делим время MS-BFS на суммарное время расчёта всех пар и выбора строк.
  #v(4pt)
  #if results.ready {align(center,image("ratio.svg",height:145pt))} else {
    align(center+horizon,block(height:110pt)[#v(50pt)#blank])
  }
  При отношении выше единицы расчёт всех пар быстрее.
]

#slide[Выводы][
  #set text(size: 11pt)
  *Форматы матриц*
  #v(5pt)
  #if results.ready {
    for lib in ("SciPy","GraphBLAS") {
      let rows = results.counts.at(lib)
      [#lib. Чаще всего выигрывали #rows.at(0).at(1) для всех пар, #rows.at(1).at(1) и #rows.at(2).at(1) для MS-BFS при 1% и 100% стартов соответственно.#parbreak()]
    }
  } else [SciPy #blank #h(20pt) GraphBLAS #blank]
  #v(9pt)
  *Переход к вычислению всех пар*
  #v(5pt)
  Число задач из 36, где удалось определить интервал перехода
  - при выборе из всех вершин #if results.ready {results.confirmed} else {blank}
  - при выборе из вершин, допускающих первый шаг автомата, #if results.ready {results.eligible} else {blank}
]
