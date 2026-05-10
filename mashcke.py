# ============================================================
#  Մաշկեի թեորեմի քայլային հաշվարկը Python-ով
#  G = S3 x Z5, V = R^8
#
#  Այս կոդը կրկնում է ձեռքով արված լուծումը.
#  գտնում է W1, W2, W3, W4, W5 ենթատարածությունները,
#  ստուգում է G-ինվարիանտությունը և վերջում ստեղծում է
#  գեղեցիկ HTML հաշվետվություն։
# ============================================================

import sympy as sp
from pathlib import Path
import webbrowser
from html import escape


# ------------------------------------------------------------
# 1. Օժանդակ ֆունկցիաներ
# ------------------------------------------------------------

def column_vector(values):
    """Ցուցակից ստանում ենք սյուն-վեկտոր։"""
    return sp.Matrix(values)


def matrix_from_action(action):
    """
    action ցուցակը նկարագրում է, թե նոր վեկտորի i-րդ կոորդինատը
    հին վեկտորի որ կոորդինատից է գալիս։

    Օրինակ՝ [2, 1, 3] նշանակում է
    (x1, x2, x3) -> (x2, x1, x3)։
    """
    n = len(action)
    A = sp.zeros(n, n)

    for row, old_index in enumerate(action):
        A[row, old_index - 1] = 1

    return A


def basis_matrix(basis):
    """Բազիսային վեկտորների ցուցակից կազմում է մատրից։"""
    return sp.Matrix.hstack(*basis)


def is_in_span(v, basis):
    """Ստուգում է՝ արդյոք v-ն գտնվում է basis-ով ծնված ենթատարածության մեջ։"""
    if len(basis) == 0:
        return v == sp.zeros(v.rows, 1)

    B = basis_matrix(basis)
    return B.rank() == B.row_join(v).rank()


def independent_basis(vectors):
    """Տրված վեկտորներից ընտրում է գծորեն անկախ բազիս։"""
    result = []

    for v in vectors:
        if v == sp.zeros(v.rows, 1):
            continue

        if len(result) == 0 or not is_in_span(v, result):
            result.append(v)

    return result


def orthogonal_complement(basis):
    """
    Հաշվում է U = span(basis) ենթատարածության օրթոգոնալ լրացման բազիսը։
    Օգտագործվում է միայն <x,u>=0 գծային հավասարումների համակարգը։
    """
    B = basis_matrix(basis)
    return [sp.simplify(v) for v in B.T.nullspace()]


def invariant_closure(seed_vectors, generators):
    """
    Սկզբնական վեկտորներից ստանում է ամենափոքր ենթատարածությունը,
    որը փակ է p(r), p(s), p(k) ծնիչների նկատմամբ։
    """
    basis = independent_basis(seed_vectors)
    changed = True

    while changed:
        changed = False
        current_basis = list(basis)

        for A in generators:
            for v in current_basis:
                image = sp.simplify(A * v)
                if not is_in_span(image, basis):
                    basis.append(image)
                    changed = True

    return independent_basis(basis)


def check_invariance(basis, generators_dict):
    """Ստուգում է ինվարիանտությունը բոլոր ծնիչների նկատմամբ։"""
    result = {}

    for gen_name, A in generators_dict.items():
        ok = True
        for v in basis:
            if not is_in_span(sp.simplify(A * v), basis):
                ok = False
                break
        result[gen_name] = ok

    return result


def restriction_matrix(A, basis):
    """
    Հաշվում է A օպերատորի մատրիցը տվյալ ենթատարածության basis բազիսում։
    """
    B = basis_matrix(basis)
    columns = []

    for v in basis:
        image = sp.simplify(A * v)
        solution = sp.linsolve((B, image))
        coords = list(solution)[0]
        columns.append(sp.Matrix(coords))

    return sp.simplify(sp.Matrix.hstack(*columns))


def coordinates_matrix_in_basis(A, full_basis):
    """Հաշվում է A-ի մատրիցը ամբողջ նոր բազիսում։"""
    B = basis_matrix(full_basis)
    return sp.simplify(B.LUsolve(A * B))


def cyclic_plane_basis(m):
    """
    m=1 դեպքում ստանում ենք theta=2pi/5,
    m=2 դեպքում ստանում ենք theta=4pi/5։
    """
    theta = sp.Rational(2 * m, 5) * sp.pi
    a = [0, 0, 0]
    b = [0, 0, 0]

    for j in range(5):
        a.append(sp.cos(j * theta))
        b.append(sp.sin(j * theta))

    return column_vector(a), column_vector(b), theta


def charpoly_expression(M):
    lam = sp.Symbol("lambda")
    return sp.factor(M.charpoly(lam).as_expr())


# ------------------------------------------------------------
# 2. HTML-ի համար օժանդակ ֆունկցիաներ
# ------------------------------------------------------------

def math_block(latex):
    return f"<div class='math'>\\[{latex}\\]</div>"


def inline_math(latex):
    return f"\\({latex}\\)"


def latex_matrix(M):
    return sp.latex(M)


def latex_vector(v):
    entries = [sp.latex(sp.simplify(v[i, 0])) for i in range(v.rows)]
    return r"\left(" + ", ".join(entries) + r"\right)"


def status_badge(ok):
    if ok:
        return "<span class='badge ok'>ճիշտ է</span>"
    return "<span class='badge bad'>սխալ է</span>"


def invariance_table(name, check_result):
    rows = ""
    for gen, ok in check_result.items():
        rows += f"<tr><td>{escape(gen)}</td><td>{status_badge(ok)}</td></tr>"

    return f"""
    <h4>{escape(name)} ինվարիանտության ստուգում</h4>
    <table>
      <tr><th>Ծնիչ</th><th>Արդյունք</th></tr>
      {rows}
    </table>
    """


def basis_card(name, basis):
    items = "".join(f"<li>{math_block(latex_vector(v))}</li>" for v in basis)
    return f"""
    <div class='card'>
      <h3>{escape(name)}</h3>
      <p>Բազիսային վեկտորներ՝</p>
      <ul class='vectors'>{items}</ul>
      <p><b>Չափողականություն.</b> {len(basis)}</p>
    </div>
    """


def matrix_card(title, latex):
    return f"""
    <div class='card'>
      <h3>{title}</h3>
      {math_block(latex)}
    </div>
    """


def pretty_pk_matrix_latex():
    return r"""
\begin{pmatrix}
1&0&0&0&0&0&0&0\\
0&1&0&0&0&0&0&0\\
0&0&1&0&0&0&0&0\\
0&0&0&1&0&0&0&0\\
0&0&0&0&\cos\frac{2\pi}{5}&-\sin\frac{2\pi}{5}&0&0\\
0&0&0&0&\sin\frac{2\pi}{5}&\cos\frac{2\pi}{5}&0&0\\
0&0&0&0&0&0&\cos\frac{4\pi}{5}&-\sin\frac{4\pi}{5}\\
0&0&0&0&0&0&\sin\frac{4\pi}{5}&\cos\frac{4\pi}{5}
\end{pmatrix}
"""


# ------------------------------------------------------------
# 3. Կառուցում ենք p(r), p(s), p(k)
# ------------------------------------------------------------

# r = (12)
# p(r)(x1,x2,x3,x4,...,x8) = (x2,x1,x3,x4,...,x8)
p_r = matrix_from_action([2, 1, 3, 4, 5, 6, 7, 8])

# s = (123)
# p(s)(x1,x2,x3,x4,...,x8) = (x2,x3,x1,x4,...,x8)
p_s = matrix_from_action([2, 3, 1, 4, 5, 6, 7, 8])

# k-ը Z5-ի ծնիչն է՝ մեկ քայլով դեպի աջ shift վերջին հինգ կոորդինատների վրա
# p(k)(x1,x2,x3,x4,x5,x6,x7,x8) = (x1,x2,x3,x8,x4,x5,x6,x7)
p_k = matrix_from_action([1, 2, 3, 8, 4, 5, 6, 7])

generators = {
    "p(r)": p_r,
    "p(s)": p_s,
    "p(k)": p_k,
}

generator_matrices = [p_r, p_s, p_k]


# ------------------------------------------------------------
# 4. Քայլ առ քայլ կառուցում ենք W1,...,W5
# ------------------------------------------------------------

v1 = column_vector([1, 1, 1, 0, 0, 0, 0, 0])
W1 = [v1]
W1_perp = orthogonal_complement(W1)

v2 = column_vector([0, 0, 0, 1, 1, 1, 1, 1])
W2 = [v2]
W1_W2_perp = orthogonal_complement(W1 + W2)

u1 = column_vector([1, -1, 0, 0, 0, 0, 0, 0])
u2 = column_vector([0, 1, -1, 0, 0, 0, 0, 0])

# Ավտոմատ փակում ենք u1-ը ծնիչների ազդեցությամբ․ ստացվում է երկչափ ենթատարածություն։
W3_auto = invariant_closure([u1], generator_matrices)

# Գեղեցիկ բազիսը պահում ենք ձեռքով արված լուծման նույն տեսքով։
W3 = [u1, u2]
W1_W2_W3_perp = orthogonal_complement(W1 + W2 + W3)

a1, b1, theta1 = cyclic_plane_basis(1)
a2, b2, theta2 = cyclic_plane_basis(2)
W4 = [a1, b1]
W5 = [a2, b2]

all_basis = W1 + W2 + W3 + W4 + W5
B = basis_matrix(all_basis)


# ------------------------------------------------------------
# 5. Հաշվարկային ստուգումներ
# ------------------------------------------------------------

checks = {
    "W1": check_invariance(W1, generators),
    "W2": check_invariance(W2, generators),
    "W3": check_invariance(W3, generators),
    "W4": check_invariance(W4, generators),
    "W5": check_invariance(W5, generators),
}

rank_final = B.rank()

W3_auto_same_as_W3 = (
    basis_matrix(W3_auto).rank() == basis_matrix(W3).rank()
    and all(is_in_span(v, W3) for v in W3_auto)
    and all(is_in_span(v, W3_auto) for v in W3)
)

M_s_W3 = restriction_matrix(p_s, W3)
char_W3 = charpoly_expression(M_s_W3)

# W4 և W5-ի վրա p(k)-ի սահմանափակման մատրիցները։
# Հաշվարկային տարբերակները կարող են տպվել արմատներով, դրա համար հաշվետվության մեջ
# ցույց ենք տալիս նույն իմաստը ունեցող պտույտային տեսքը։
M_k_W4 = restriction_matrix(p_k, W4)
M_k_W5 = restriction_matrix(p_k, W5)

M_r_B = coordinates_matrix_in_basis(p_r, all_basis)
M_s_B = coordinates_matrix_in_basis(p_s, all_basis)


# ------------------------------------------------------------
# 6. HTML հաշվետվության ստեղծում
# ------------------------------------------------------------

# Կարևոր.
# Python 3.11-ում f-string-ի { ... } հատվածի մեջ չի կարելի գրել r"\..."
# դրա համար բոլոր LaTeX կտորները նախապես պահում ենք փոփոխականների մեջ։

G_TEXT = inline_math(r"G=S_3\times Z_5")
V_TEXT = inline_math(r"V=\mathbb R^8")

PR_TEXT = inline_math(r"p(r)")
PS_TEXT = inline_math(r"p(s)")
PK_TEXT = inline_math(r"p(k)")
PS_ACTION_TEXT = inline_math(r"p(s)(x_1,x_2,x_3)=(x_2,x_3,x_1)")

W1_PERP_TEXT = inline_math(r"W_1^\perp")
W12_PERP_TEXT = inline_math(r"(W_1\oplus W_2)^\perp")
W123_PERP_TEXT = inline_math(r"(W_1\oplus W_2\oplus W_3)^\perp")

DIM_W1_TEXT = inline_math(r"\dim W_1=1")
DIM_W2_TEXT = inline_math(r"\dim W_2=1")
U1_U2_TEXT = inline_math(r"u_1,u_2")
W3_TEXT = inline_math(r"W_3")
LAMBDA_POLY_TEXT = inline_math(r"\lambda^2+\lambda+1")

W4_TEXT = inline_math(r"W_4")
W5_TEXT = inline_math(r"W_5")
W45_TEXT = inline_math(r"W_4,W_5")
ANGLE1_TEXT = inline_math(r"2\pi/5")
ANGLE2_TEXT = inline_math(r"4\pi/5")

DIM_V_TEXT = inline_math(r"\dim V=8")

BASIS_BLOCK = math_block(r"\mathcal B=(v_1,v_2,u_1,u_2,a_1,b_1,a_2,b_2)")

W3_MATRIX_BLOCK = math_block(r"[p(s)]_{W_3}=" + latex_matrix(M_s_W3))
W3_CHAR_BLOCK = math_block(r"\chi(\lambda)=" + sp.latex(char_W3))

W4_ROTATION_BLOCK = math_block(
    r"[p(k)]_{W_4}="
    r"\begin{pmatrix}"
    r"\cos\frac{2\pi}{5}&-\sin\frac{2\pi}{5}\\"
    r"\sin\frac{2\pi}{5}&\cos\frac{2\pi}{5}"
    r"\end{pmatrix}"
)

W5_ROTATION_BLOCK = math_block(
    r"[p(k)]_{W_5}="
    r"\begin{pmatrix}"
    r"\cos\frac{4\pi}{5}&-\sin\frac{4\pi}{5}\\"
    r"\sin\frac{4\pi}{5}&\cos\frac{4\pi}{5}"
    r"\end{pmatrix}"
)

FINAL_DECOMP_BLOCK = math_block(r"V=W_1\oplus W_2\oplus W_3\oplus W_4\oplus W_5")
FINAL_DIMS_BLOCK = math_block(r"1+1+2+2+2=8")

STANDARD_PR_CARD = matrix_card("p(r)", latex_matrix(p_r))
STANDARD_PS_CARD = matrix_card("p(s)", latex_matrix(p_s))
STANDARD_PK_CARD = matrix_card("p(k)", latex_matrix(p_k))

W1_CARD = basis_card("W1", W1)
W2_CARD = basis_card("W2", W2)
W3_CARD = basis_card("W3", W3)
W4_CARD = basis_card("W4", W4)
W5_CARD = basis_card("W5", W5)

W1_INV_TABLE = invariance_table("W1", checks["W1"])
W2_INV_TABLE = invariance_table("W2", checks["W2"])
W3_INV_TABLE = invariance_table("W3", checks["W3"])
W4_INV_TABLE = invariance_table("W4", checks["W4"])
W5_INV_TABLE = invariance_table("W5", checks["W5"])

PR_B_CARD = matrix_card(inline_math(r"[p(r)]_{\mathcal B}"), latex_matrix(M_r_B))
PS_B_CARD = matrix_card(inline_math(r"[p(s)]_{\mathcal B}"), latex_matrix(M_s_B))
PK_B_CARD = matrix_card(inline_math(r"[p(k)]_{\mathcal B}"), pretty_pk_matrix_latex())


html = f"""
<!doctype html>
<html lang="hy">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Մաշկեի թեորեմի հաշվարկ — G = S3 x Z5</title>

  <script>
    window.MathJax = {{
      tex: {{ inlineMath: [['\\\\(','\\\\)']], displayMath: [['\\\\[','\\\\]']] }},
      svg: {{ fontCache: 'global' }}
    }};
  </script>
  <script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>

  <style>
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Arial, sans-serif;
      background: #f5f1ea;
      color: #1f2933;
      line-height: 1.6;
    }}
    header {{
      padding: 42px 7vw;
      background: linear-gradient(135deg, #2f2a24, #6b513d);
      color: white;
    }}
    header h1 {{
      margin: 0 0 10px;
      font-size: 34px;
    }}
    header p {{
      margin: 0;
      opacity: 0.9;
      font-size: 17px;
    }}
    main {{
      padding: 30px 7vw 60px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
      gap: 18px;
      margin: 20px 0;
    }}
    .card {{
      background: white;
      border-radius: 18px;
      padding: 20px;
      box-shadow: 0 10px 30px rgba(31, 41, 51, 0.10);
      border: 1px solid rgba(95, 80, 60, 0.10);
      overflow-x: auto;
    }}
    h2 {{
      margin-top: 38px;
      color: #3f3328;
      border-left: 6px solid #b08968;
      padding-left: 12px;
    }}
    h3 {{
      margin-top: 0;
      color: #493729;
    }}
    h4 {{
      margin-bottom: 8px;
      color: #493729;
    }}
    .math {{
      overflow-x: auto;
      padding: 8px 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      background: white;
      border-radius: 14px;
      overflow: hidden;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid #eee2d6;
      text-align: left;
    }}
    th {{
      background: #efe3d5;
      color: #3f3328;
    }}
    .badge {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 13px;
    }}
    .ok {{
      background: #dff5e6;
      color: #147a3d;
    }}
    .bad {{
      background: #ffe0e0;
      color: #a12a2a;
    }}
    .note {{
      background: #fff8eb;
      border-left: 5px solid #d6a75d;
      padding: 15px 18px;
      border-radius: 14px;
      margin: 18px 0;
    }}
    .vectors {{
      padding-left: 18px;
    }}
    .big-result {{
      font-size: 18px;
      background: #fff;
      border: 2px solid #d6b18b;
    }}
  </style>
</head>
<body>
<header>
  <h1>Մաշկեի թեորեմի քայլային հաշվարկ</h1>
  <p>Խումբը՝ {G_TEXT}, տարածությունը՝ {V_TEXT}</p>
</header>

<main>

  <h2>1. Ծնիչների մատրիցները ստանդարտ բազիսում</h2>
  <div class="grid">
    {STANDARD_PR_CARD}
    {STANDARD_PS_CARD}
    {STANDARD_PK_CARD}
  </div>

  <h2>2. Մաշկեի քայլային կառուցումը</h2>
  <div class="grid">
    {W1_CARD}
    {W2_CARD}
    {W3_CARD}
    {W4_CARD}
    {W5_CARD}
  </div>

  <div class="card">
    <h3>Օրթոգոնալ լրացումների չափողականություններ</h3>
    <table>
      <tr><th>Ենթատարածություն</th><th>Չափողականություն</th></tr>
      <tr><td>{W1_PERP_TEXT}</td><td>{len(W1_perp)}</td></tr>
      <tr><td>{W12_PERP_TEXT}</td><td>{len(W1_W2_perp)}</td></tr>
      <tr><td>{W123_PERP_TEXT}</td><td>{len(W1_W2_W3_perp)}</td></tr>
    </table>
  </div>

  <h2>3. Ինվարիանտության ստուգում</h2>
  <div class="grid">
    {W1_INV_TABLE}
    {W2_INV_TABLE}
    {W3_INV_TABLE}
    {W4_INV_TABLE}
    {W5_INV_TABLE}
  </div>

  <div class="card">
    <h3>W3-ի ավտոմատ ստուգում</h3>
    <p>Սկսելով միայն u1 վեկտորից և փակելով ծնիչների ազդեցությամբ՝ կոդը ստանում է նույն ենթատարածությունը, ինչ ձեռքով ստացված W3։</p>
    <p>Արդյունք՝ {status_badge(W3_auto_same_as_W3)}</p>
  </div>

  <h2>4. Չբերվող լինելու ստուգումներ</h2>
  <div class="grid">
    <div class="card">
      <h3>W1 և W2</h3>
      <p>{DIM_W1_TEXT} և {DIM_W2_TEXT}։</p>
      <p>Ուստի երկուսն էլ չբերվող են։</p>
    </div>

    <div class="card">
      <h3>W3</h3>
      <p>{U1_U2_TEXT} բազիսում՝</p>
      {W3_MATRIX_BLOCK}
      <p>Բնութագրիչ բազմանդամը՝</p>
      {W3_CHAR_BLOCK}
      <p>Քանի որ {LAMBDA_POLY_TEXT} բազմանդամը իրական արմատ չունի, {W3_TEXT} չբերվող է։</p>
    </div>

    <div class="card">
      <h3>W4 և W5</h3>
      <p>{W4_TEXT} և {W5_TEXT} երկչափ են։ Նրանց վրա {PK_TEXT}-ը պտույտ է համապատասխանաբար {ANGLE1_TEXT} և {ANGLE2_TEXT} անկյուններով։</p>
      {W4_ROTATION_BLOCK}
      {W5_ROTATION_BLOCK}
      <p>Այս պտույտները իրական ինվարիանտ ուղիղ չունեն, հետևաբար {W45_TEXT} չբերվող են։</p>
    </div>
  </div>

  <h2>5. Վերջնական բազիսը և ծնիչների մատրիցները նոր բազիսում</h2>
  <div class="card">
    <p>Ընտրում ենք բազիսը՝</p>
    {BASIS_BLOCK}
  </div>

  <div class="grid">
    {PR_B_CARD}
    {PS_B_CARD}
    {PK_B_CARD}
  </div>

  <h2>6. Վերջնական արդյունք</h2>
  <div class="card big-result">
    <p>Վերջնական բազիսի ռանգը՝ <b>{rank_final}</b>։ Քանի որ {DIM_V_TEXT}, ստանում ենք ամբողջ տարածության վերլուծությունը՝</p>
    {FINAL_DECOMP_BLOCK}
    <p>Չափողականությունների գումարը՝</p>
    {FINAL_DIMS_BLOCK}
  </div>
</main>
</body>
</html>
"""


# ------------------------------------------------------------
# 7. Պահպանում և բացում ենք HTML հաշվետվությունը
# ------------------------------------------------------------

output_path = Path(__file__).with_name("maschke_visual_report.html")
output_path.write_text(html, encoding="utf-8")

webbrowser.open(output_path.resolve().as_uri())

print(f"Պատրաստ է․ բացվեց HTML հաշվետվությունը՝ {output_path.resolve()}")