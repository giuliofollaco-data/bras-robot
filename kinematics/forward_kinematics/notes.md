Dans la convention de Denavit-Hartenberg modifiée (Craig), chaque repère $\{i\}$ est attaché directement au corps rigide $i$ (et non à l'articulation suivante comme dans la convention standard).
Voici la procédure pas-à-pas pour placer les axes et les origines des repères intermédiaires (pour $i = 1, \dots, n$) :
1. Placement de l'axe $z_i$.  
• L'axe $z_i$ est toujours aligné avec l'axe de l'articulation $i$ (l'axe de rotation pour une liaison rotoïde, ou l'axe de translation pour une prismatique).  
• Sens : Le sens positif de $z_i$ est arbitraire (on choisit généralement celui qui correspond au sens positif de la coordonnée articulaire dans le modèle physique, ici ton fichier XML MuJoCo).
2. Placement de l'axe $x_i$ et de l'origine $O_i$.   
Le placement de $x_i$ et $O_i$ dépend de la relation géométrique entre l'axe courant $z_i$ et l'axe suivant $z_{i+1}$ :  
• Cas 1 : $z_i$ et $z_{i+1}$ ne sont pas coplanaires (droites gauches). 
Il existe une unique perpendiculaire commune entre $z_i$ et $z_{i+1}$.  
L'axe $x_i$ est porté par cette perpendiculaire commune, dirigé de $z_i$ vers $z_{i+1}$ (soit $x_i = \pm \frac{z_i \times z_{i+1}}{\Vert{}z_i \times z_{i+1}\Vert{}}$).  
L'origine $O_i$ est l'intersection entre $z_i$ et cette perpendiculaire commune.    
• Cas 2 : $z_i$ et $z_{i+1}$ sont sécants (se coupent en un point)
L'origine $O_i$ est placée au point d'intersection de $z_i$ et $z_{i+1}$.
L'axe $x_i$ est perpendiculaire au plan formé par $z_i$ et $z_{i+1}$ (donc aligné avec $\pm (z_i \times z_{i+1})$). Le sens positif est au choix.  
• Cas 3 : $z_i$ et $z_{i+1}$ sont parallèles. 
Il existe une infinité de perpendiculaires communes.
L'axe $x_i$ est dirigé de $z_i$ vers $z_{i+1}$, perpendiculairement aux deux axes.  
L'origine $O_i$ est choisie librement le long de $z_i$ pour simplifier les calculs (le plus souvent de manière à annuler le paramètre $d_i$, ou en la faisant coïncider avec un point remarquable du corps $i$).
3. Placement de l'axe $y_i$
• L'axe $y_i$ est entièrement contraint par le produit vectoriel pour former un repère orthonormé direct (règle de la main droite) :
$$y_i = z_i \times x_i$$
Cas particuliers des extrémités (Base $\{0\}$ et Effecteur $\{n\}$)
• Repère de base $\{0\}$ : Il est fixe. Par convention, on le choisit généralement confondu avec le repère $\{1\}$ lorsque la première variable articulaire est nulle ($\theta_1 = 0$ ou $d_1 = 0$), ce qui permet d'annuler $a_0$, $\alpha_0$, et $d_1$ (ou $\theta_1$). (Sur ton schéma, tu as gardé un repère $\{0\}$ décalé au sol par rapport à $\{1\}$, ce qui est tout à fait valide si tu veux intégrer la hauteur de la base directement dans la table via $a_0, \alpha_0, d_1$).
• Repère de l'effecteur $\{n\}$ : Comme il n'y a pas d'axe $z_{n+1}$, on aligne généralement $x_n$ avec $x_{n-1}$ lorsque $\theta_n = 0$, et on place l'origine $O_n$ à l'intersection de $z_n$ et $x_{n-1}$ (ou directement au niveau du Tool Center Point / bout de la pince via une dernière transformation fixe).