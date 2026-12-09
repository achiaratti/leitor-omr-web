/* =========================================================================
 * Reconhecedor CNN de Dígitos Manuscritos (0-9) em JavaScript Puro (Offline)
 * Pesos: ONNX Model Zoo mnist-12 (Conv 1->8 5x5 -> Pool 2x2 -> Conv 8->16 5x5 -> Pool 3x3 -> FC 256->10)
 * Acurácia validada no conjunto de teste MNIST (10.000 dígitos): 98,90%
 * ========================================================================= */

(function (global) {
  "use strict";

  const WEIGHTS_B64 =
    "FukRvN2Xcr4jQgK/9ziEvSA3ET7Aixe/m1jzvkghSr3HqUQ/6eSGPmvI+75Wz2M9bm2CPxgBDj/WIeK+ql0jvgq7Dj9Lkxc/WOiW" +
    "vlr5HL/4sB09m3FnPjnNX77QUvS+WlqVvqxbI72h2F8+J1n/PoLr2D4M2kY9XjjPvRTHjb61JZC7wvQGP7OLzj5AdRq+50SnvijN" +
    "Ir5Ozrc+F8q+PkJTEb+gfMW+RN0xvp+CaT4UXqo+1fXCvrP8ar6vqIe9QpBuvP/fkT6MB8K85gbWPW3bgT4fOrk+6+IwPy56qz78" +
    "gNU+PAjFPnCoqD7p2Hg+CSrwvlWQm71b/hO+ZboxvnCxfL6jAXm/szI3v0/ICb9J5R2/cJvlvibCS76fraq+KbqyvmeKFb6KP4K9" +
    "JTiXvmQyqr7o7qe+vTeivfnEY75DGvS+/cVXvpSja70qqyc+m9wlPkyQyL5doMC8B3P8PaSrLT2yhWk+cp7BPaZ7vj4Op2A+bYE3" +
    "vD2GOT6isKc+hsWzPjEa7jxfPlY+cnKuPgywW74+9Pm9UAIcuysoZ75HCCW+zF62PTXlUT68GSC+0hFnvq3lD7+IuHa9GiTSPvhc" +
    "bbxYKfO+8GUQv+qr7L3XgRE+trCNPj98Lj2yOT28Dd0ePFIFfD4xKCA/YuouP3m8cT7rByq+vemqvnjIQ77dIFs9/PgQPpBCOz4Q" +
    "Twy/Tbg7v7KYFr8DucS+CVAKP443sT6dLIG+Bm2xvib6V74pb2E+r64oP/7Euj6OegQ+vmDgvYWwdj2PD5s+eKxyPrA08D7vpmQ+" +
    "R6XIPWQ6Dz8WlFu+qVTqvuToWL7sk7o+RWD5Pla70L5pwNu+AXx9voxx1D5Ym5k+AXHqvtCam75ZYLe9NF2OPt1a6j0XczC+JQ+0" +
    "vnGtG774hLI+iEE+PhQtkT2TZQk+PCo9vSbttLxILAe++MW7PVYqbT6w8q0+wQIpPnHCwD7utUc++l2hPiIwET9XrPG9eq9IPpG8" +
    "Bz79v0M90dkIPvl16DyOfQ6+/Fn3veRFSr7elQC/cbsSvUtiQr4a5tq+iMqRvhnrQr6raiW+tR/evneuuz2pDYq8lSyFvUvmBr61" +
    "Qqc8pAj4vQrjRr1cZbq9rzfXuzF8A74VB989z4asPUhuLL6D64q+TdubvIjZjT2c0SI9Gu5AvDFpgb0Hexq++0jmvT8Zjz2Jh0k6" +
    "ibeqPUVkOb4qs/K9RY5dO4GqgD4ZQ0Y+91NfvTU3A77dHNm+Ro+KvozWhL4h96U97Sm0PY8AHzw872q+IxuDvXi7sjylR0u9pogt" +
    "PgREcT77NZ+8GUYKvkRYL70+Qoe9Aps+PlXXOT75XBS+9pz2PDo0D75vqeg9bSPXPbIYUj0Dsmw9Z8kevt8xCb7sgqE9UJXuPXKN" +
    "Cr6bBP+98hxUvo3QEb78uXu9kLOtvXX7Qb5q7GG+y8NdvhiHsb2k7YQ9rcKEvovb1L0Je6q+n+EJviufAb14suc87Wu3PQin3r0A" +
    "8D++AS5lvthR0z1n/kK9GRTZvDwUsLxOHes8YQdEPX9Ry7o+tdQ9Rky0vb78YL2MG509MmfYPAP7g77mq5G+IqFVvq+Qkjwe3Yo9" +
    "PLgMvfr0m77trAG+aM4qvIR68D0Q9y0+KFeJvRl+YT3+CDM+BCyGvW1RDr7NAp6+9wXWvQp5vT0ilJk+1mZ6PY9DZb7Z916+PJex" +
    "vYN4DT2ggvk92dwSvrO6EL5gtdi+YwMRvb3KWT1oJ8Y8lqeDvB6Z9r1VgSa+nyLGvV8GEj29kl08zE4TPl98oTxvoqy+/4JkvjHr" +
    "Jb6Yfys+33DnPvgfiT6+rf+9GX5fvs29GL7iu5u9UNeDPsOw0j1/T4U9koLXvml0n77PhBO9B6s/PUmF6j05D1q9Vm0Lvv1diL5a" +
    "Llq+77/9vNuaXj3Pni6+L1uUvp+nKb01j3y+DV/LPVLuRz4YDcm9kn2KvhddGb66Qa+9L5UBO4iIXT16ej89wfEkvtq0vjxZkYU9" +
    "i9R7PkFgeD1wOlI8S/nBvSm02L3J2Go+7zRRPtMbuL0pe32+lbsTPk/SVD0ZQMS8X83MPYj4ab2+WJu9UkxrvTyQUT30UrE95BR/" +
    "PRw1Hr6b4w++dJ6lPBpp4jwkI9C9gF7rPNQUA76Ucmi+b52Jvk5wCD7/4p89+9T8vRnjFL4SDjG+zGmZPULgWz7E2pi8Glg+vFON" +
    "Ib7U8iC9EPZqvKghD70I0Aw+AuWAPkMnMz2GC8m+4I2fvWWTGT5HIVM+bFAQvozHRb6DmjG9c8i4PUdIXj4PCay93xRPvp65Br6D" +
    "isy9LkfhuvEnvL6Gx56+Yy/TvvWvBL26vxO+3W+qvZ/uhL24Ioi+X+hxvVWL0b047RQ9t2oMPsKHGb1CIr+9vhXiO5fapTyIbms+" +
    "1L8TvNNIL74ovDi+Esy9PDy8Hb5EGFa8zv0Hvc+Err2sP2O+eBeBvsEoPb7jS2a955nDPc5Y1L0z2y2+myMhvj3Z7jo/Rsg78pPE" +
    "u9EOVj5t3YI9FFwpPkiijT5mfWu9ZTayPZNGFz49ugs+I0gcvMviAj7Zz5C84oefvVf6Bb2sRBu+kq8LPhlG9jyYYpK9dyMhvj6P" +
    "o72aI8c81pvXOx8ADr43UOg9FyRzPiRZib20UAK+EnnGvLvkXj6zSnY+tq5pvgl0DLwj40i+x+S2vTm3Nr6Z6Eu+dXKevoaz4r3G" +
    "avS9BcQqPSsaPDzlh7m9hVwlvoZ+Jb55wb+91UTPPegYbD4jEKs+rIkivmlG5bzV7hs+u9QHPQ73UD54Wdw9nDgCPoSK2DxO+T2+" +
    "OVxcvocSG74pCEe+QTzQvSraiL3b8zm+3d9mvqvefr1wZVe+OXGyvXrYBr7K8PO9XysZvv6tzD3Q1PQ9XOxpPrsu6rz/JDU9QEwh" +
    "PmwtvD0A52g+q6WyvPdJRD4665Y9lWZIPdyZIL2RukC9AGlqvlUIFL2rrik9TPmeveexhb58x7q9uRMxvjsQdL7VrtU9YHX/vCns" +
    "gruGVUy9/7oLPuBzXj5WfU290fArvU3rgb2PIY290e8LPAV0eT4vOg0+6702vAtcEr7LYOQ9z8eVPSTKs719LUk9G40/vfEJQL78" +
    "Yyq+4xBQveKUrb2Nwts8KiOxvYz0Pr5oN/E7b6cLvh/qdr69E42+jBzZvakpV7o9jZ69p53mPdrnyD2HRiK9IiEDPt4+sz2XdIo+" +
    "eoxPPmSAVD70BCM93NwYvgSov71z4dy9aGJHvm2mir5QcCC+0hXavEy4xj2WWg68YVJ3vNLyN74cD3C9bAOivYj5Yb6FWdw9g0QC" +
    "v3Ssnr5z1hG+2AdkPGJICL2EkHq9+3JpvjP1LL5HZfC9N1q6vfAGhT2sRnG+zDaJvKxg7zxntVY+LHMvviK0oD6naGM+1Rlzvgje" +
    "Lr6MOl++4EFLPgv7LD5OLXw9FVsvvcBpib6SzIc9oXWVPtLMGT2bWSs+Y8+lvleKhL5at5S9nhNIvnYbkT2RZ508SHWVvYptYb2Q" +
    "S9i8RoBAvipAvj2e1kG86aw8vj3o+LyMBKa91EvyPbkTCz31Oxu+ZTn/vRBBuD6Vkps+55wjPpZ58D2LAzI+KXRePka1ybyQfVS9" +
    "0KukvFD/2T36duy9DvDRPS4Wgr09m+69DbwIvgfrlL1YHKA9qwWhPC582T3AVKk9CxMePpsRl76dukS+UK6VvR/FQz0XrU4+R9Ji" +
    "vk5Vkr5Sycm+fTEEvitZjL0rLoI+04/HPVWWb73anwy+6YOBvurahz7b5Tk96vh+PSPdNz4QdzM+Nk61PcBYvTzIvZ29+e6fPc+5" +
    "Pr0AjKy9WleEvU+IAL72Iqy9QLhoPHwOET3klyi+2oB6vjsjvb7H1Ti+87sOPoXB0j09v8y9fBcfvr+Ozb6xFKQ9Z1DuPd78Rz0M" +
    "4lM+kH7WPXMPmLuBKnc7KFpBvkJ3uz2Co7W9CT4+vaSdJb7STh29qjNHvROIVL10/IY9D8yzPHyjAr40SUa+rUiKvl5MwT2qw2g+" +
    "2EzDPQvNJr0ho3O+P2sPvmk6JD348Vs+6C+OPS78mz7fa4q9liN3vURqY7yUp2Q+Y6n2Pc0DgL3KMZ+9i9GPO71Ch70CCJq+GhAO" +
    "vhw2Yr5fMiW+clmLvtFkkb65zly+PQqXvc6mSL4A5Yu+MWiGvlbEPr6+22Y+JIStPErsVDoeRTc8jM6GPVP5Cb0UdlO+FItSvgRx" +
    "VL5CdqK8yOBOPQ6KmjuqFE69vuJxPqDzg70DA1s9Yr6JPuX2sD75ZFE+bb3UviENfL4L/9W9FIc3vcKg3Dy2ULI9d8xlvgZ+ar6d" +
    "Q9U7CBeUvPU4rD4hO1M9s6PRvYzWbL3+GSS+k+gevJA/Vr687LI9rEPKvVPPC77lSVC9Gk8jvmFmpj0o8m89Gq9nvSSyPbwOvAC+" +
    "F10dPqfsEL3sgKe8g6kpvsVzqb6bmGW+KQ6VPJ9jab68AY49mIz/Pcta/j2snk29VR2+OmjAxz3L4YU+Z/YtPRztu701Nog+QFRF" +
    "PDEHgj35XZU+a9hWvijbpb3zGBu+1LuKPIkH1zwdUJO+BV4fvvBS7b0+7Cm+0RVHvS9Qu73pUa++gO6ovcPpFb6Zv3w9qJKDvaux" +
    "1z0phAU9rnYkvdpqK73A7RW+vXc+PbwwRL4mEse9mT7bvL+2DryE2Du+2hAFPYfaYD01dWc9clO5PYcqlb22/yY9+AeRPMHFvTwY" +
    "7K49aBCWPU1Plz21h0k+7xEIPpgcpr1xg7y9HI2tvIIIhT0pYIg8brhMvqC2yL7Bo1o9XOEXPq+AgrzSxz+9Ni1AvjLYHr0nxMS9" +
    "aTR3vt794b0Oo/+9G9dGvtgzWL64Abe9Hbnlve+DSr7jtem9Yxp0vYUtyj1SsEe71j/CPZ9mjb6EcI2+nfHbPavpKj4LCB++msjN" +
    "vWkVZ72xdS2+AIXiPdDDA74cHmm+fDzFvXi90L3R9NG9K2+6vaZQyr3FqAG+96ePvc+HCb2R2lC+raUOvm8qZr7EIKu9cnTDPHu6" +
    "JD74qCG+uBNyvmgTP77H3qk9xOH8Owd3Qr6y3Ba9OJIRvqrrO72gQxc9yd+Qvlx9Kb5+9j2+VJFrvquONr3HKVS+GR5/vcvE2byj" +
    "9rm9s+yQvATpWr6BBy6+NupOvYZ0JD5jeta9nbw8vllup72Wn8U82emhPh3sqLxtyxe9VzyCvKfcjj2B6dA+RtFEPsW6G76y+KS9" +
    "BX5CPqvbgj7ZqLk7hjmCvSCgwLyivek83ybdvQOKoL255+I7VHb1vEyAUD4KAdM95197PTzr2L3OFJ09LemIOjfSRD45Um89ni1W" +
    "vqzJ4r1IThs+WBwYvcLnXb1Lg2a9OjstPpAIMT7hLZO9CowevnJFxz3prbC9GqQaPUW2+L2XozS+z14ZvdEr+L0LTYW9u+89vNxy" +
    "Pr5dxTM+hohpPklt5j0GA6s9bND2vdXzLz7eo1o+Aj9gPc9Vgz755Ti9oiCdvXwD8bwlCMM+ij7wPZq7gTwTlDe+SyKQvHkO1z3p" +
    "UOc7sEp1vaWbkrtSyw++tcuIvbsvR75kT0S9EblmPFaMWb0flMc9X7o6Psp1iz421Rc+yy/fvdgfybtgP248BxXvPACsLb2eMxW+" +
    "m7yHvgJzT77CZW2+Ig5EPga5CD4jsxu+hpxhvuJSlr6E2ZO9525WvUNQkD1uGis+Oe8mPna2Ob2vVim+PDUhvjubsL3Xlg+8ecGF" +
    "vU3X7712A5S+O8MRvqc7j720Tpa9zplAPWXEkD2RwD48pYvIOsAviT6TW9Q+u+ypPh12WT3v6bq9iH26vXHrpL1W0Z69ntUbvio4" +
    "jr36jSO+FxuQPF5riTy4g9W9y2oavgCtCr7YFGG8DivfvNr3+D3I/kq+8FvVvIYF0jz9zXG9oP9mO9JOwb1a1QW+hKRxvqfg3L3D" +
    "DYm+CUePvflb3jwGHpY+iyB4PgZn6D2fxsI9fE+Uu8uAjT0zPPI8GPUGvWRZq73WFiC9SyAUPWY/dr1Q/a89QX6Nva/AGj0Wq+c9" +
    "0SyVuwCdVL0BEYe9rtcdvWQKkrybzV2+SIqHvnXPb77hYQ2953jIPWtNOz7pGCQ+QjN7PoBCMz32F0o+MtmWPUeVZT6T3HW9QNuL" +
    "vME/xr0JnMO9KBHFOzadAL7rOcY9ymgkPjOCwr3+p4e+L+NQvrt1YTweRhw98eK/vSoHIb7KMJK9zj/bvdznCL0HHxg9+N24vUiQ" +
    "rL1x3gC+ysYavhpu5DuvZVU92taqPBA+5j3jUtS9YCwZPdNOhz2KwN48HDFiPAUs473C/Wy+LcI7PeOIqD372ma+2wDSvZkj370C" +
    "Zsi9qoL7vKWlQT4i3jU9wYuavE+ICr4zQC++fAQ5PlVW3T0nzoK8AGALvmgdX7512vK9VR+4vUgUA74f0XW9M6S+vbvUKL6sf429" +
    "VP1mPU+AqD265wG+6vydPac6pz4bCSM+naolvcDiAL69OYY+v/SjPidz7z0Dvpc+jNTSPkXTgr1pPsU9TsLQvY8QlL0gr5E8Dvv5" +
    "var1jD3H+6S+ihHlvk9DWb6ggTO9N4FSvmQxTr7IxWe+WmqmvpDXPb0G+hy+QOA1vvBLtr0D/6a+1u7YPeIalj7H07w9RALcvU81" +
    "771wHOU9VH0kPjKrQz4D04q8khK6vbYGDjyFRrS9K2piPtTXoj7w8w2+VK93PZecJDySamY9+QNlPq2fJz26SYS7G+NJOgZ6jz4S" +
    "c/Q8l0wLvbFvUr67MV2+fM7Svnc+Sr5Mll2+AwsGviX0Y75OboG+ZVOJve7vA746yOU8RhCJPQy2qbx6fq+9TiEqPhYACz7CHlU9" +
    "Db8avsXOM74LIVE+OMdjvbTkHr61UYG+kLY2PdZQKT6Dlp8+E4Q6PKVBdj2kdBu+TgLgPPwuPb1Tdsu9PTO5PRW1+r013Wa9S0bK" +
    "vVd55ryXzMa9U5Hruwg2OL7FHIO9TofevFS1ir4/eji+khe+vk71ezyPA2G+ur+TvHhlHb5egSq+W78DvvKNir4EDyi9X2QiPvJj" +
    "5T1r9KQ9NIJJvrD/tb6uwQs+UV5fPrBV9zyxkzq8VPFovnY7gbxIQi0+52EdPo3lgD0aNCC+khdQPGWdDz23edO8Q7rFvLybObys" +
    "9CU9Xqv/Oy7U2T3l4iq+E92vvm3For0IJoi9L2vBuxAjKr5e4L6+v4Rfvk4H+j0Fq5I9oP/uvXZohb7yReS9nOKrPjgFwz3eOL49" +
    "D2+yuofJPD3Oct49Js+MvdERkj1owx89lHqDvEG2IL0BmB6+KaT/PbeaVj7OQwm8sjmFPGP0Bz4iH4k9mxoSvsoQRT0V3SI+31cr" +
    "Plkg8b0HdRC+h3SNvcyC/D2Pes29CFAHvXcckr1WSVG9LV9cvkt9Ib5jyO89O7cpOanbFj7tnmy8G8edPRcCBrwj1cK9heyrvOL7" +
    "/D0rXAU+gFaePdw7tj1dqlw9Ap1KPRw7U72gqyQ9Dph2PTwepD1gv0w+cfw8Pgyjgb1TcXi84LfKPXkcTz6y6sK9QgEkvrEsbL6p" +
    "eou9s9abvRbZmz3e+DI943J2vYgpXb6IGh2+qzVLPTfOYTw00A2+zWwAPkhguz29eK29OHOZvXiPvjwU5JI+932UPtrVyb0jIMu9" +
    "TUtFPsd+fLyl54w98T82vvtRZTye/Bi8wNrOvmUcur4zAsk8UqbvvayQSb5unni+lwGXvkGFw71y/Zi++y5WvtIwhL2Rib+9NcQF" +
    "vpMYnr0fHH68HmIIvlT1zT2Gozy+gzrvPTs4Dj4vKQa+ZHmqPO6KQzysw4g80nz8vViHMb4l1No9zD1TvtlBJ7tHTaS9f2WCvGNA" +
    "Xz73qEq+Q2ArvsYjg70ENQK+NVwHPtI2Gb5P59i9wkWGvcvFxD36QuE+jnLsvdXwQ77Keym+UiwFvoHDcr0oI1K+J9KZvjngD75+" +
    "31I89polPqFlZz3mUF2+PB8SvstPRr0DFYU9W3fLvH2XVr7B+Ae+dTlVPuypmD58q8q+b2yhOjN8JD78yxg+eBIwvnaOZb7FsPq9" +
    "jvb7PCL7rr2P6HW+cS1UvhY9570WTZ+9KIT7vnx6hb7odsA9r0h3vSgTML4GPMK9zVJxPkDw9Dzi9Qi+ei3vvSBzgj1BjUY+6UaV" +
    "PI5q5r39b7i9hsB0u2oMKr1wvOI8qVCJvfRV3b0KFpU9t93EOey+DD5VQqO9lLVNPfu0mL2ioBQ9mMWJPfC8oDzasua7Yh0hu+4Y" +
    "Fj6dlri9/vGMvFreQrvmlSY9u3YIPgRARb7lwB09ZZqbPad/H72zi1A+u5ZfveL7B75k3C6+9yaqPVQ+Ez1fHgc+4O9nPQF8F77R" +
    "p1K9WxLMPDaBwj0epLM9ge88vpSop75udzC+Wbh/Pv/64z2WYvq9GIKIvqTNY73FRq0+UgAwvD/KCr45L7+8A2UivpcaCD6+lyq+" +
    "XhYWPbEBuj7ZT6277v62vYrbK74GuNQ+ChCsPTHos7uP6DC+rPY1vuo0gr5JckS+rRJcvqXN+DyJJ52+kQUXvvUVJ77rpbm8yLki" +
    "vq+isL5Iyoc8TsyCPmjR1j5gAjW+C90mvnIOGT5xvE49P8ItPT0Wp76nPKK8t82wPWjUODzWxDG9y6DVPPTlvD0q0Aq8OJS7vLAG" +
    "4L3MjkM9o8uwPaUhsr2p9NO97dJyvnMleTyA1ps+4e0HPSLEK74g89w9cVMSPhEhIj6RE9C9zR5nPp9WnD1SUBE9FmITvIjGej4j" +
    "hjI9GeMHPlRu7r32WkA9vaQAvgyWBb7hmYQ+mcIVPqzeZDztLTm+YDr7vWrkXT5FkAU+oOZ9vsbTnr0cr9g9kdGwPm/1Gz6ztji+" +
    "1TqcPZfLJb3rlKE+bkpxvltGyr07Laq8JcADPv9u/ztID2S9G60mvU1HlDzds5s9tvAXvY1qRr6fQIy+KThwPXGgojvADce90GRJ" +
    "voKpnb0Y52I9Mw4VvbFBg76HJBI+WdKLPSXADL1L+Fy+FUZNvmN7Mj4DgiG8vD8xvvL2gTyXjQ691xiWPZLMFz4AB2c+6irAPcW5" +
    "yzxKlNY81m5APa7BNDxobOi9ZToFPkwB8jzmXac91X00vpvbgr59Es09TibnvV01ab4TWYO+DQRKPgEemD6Pewq+xVsuvpZbPb6f" +
    "p3I9zHSpPYJu+r25C/A9sA56Pr3XrT57uCS85qtSvgMN4b0WAoO8Rr6wvTkYYL465py6o3TGvQh2kr7XRoG+dRKXvsaOS76jG32+" +
    "su2EvqoD2b3tcRu+7tgHvmz9sb5m2LS+hLDcvFIGOb0++wk+tS6GPaxI8D36lDw+n25RPtRUH75XZA2+wqg9vZ2Lgj2XPUo9Nyk5" +
    "vukOeL1DkGq+W4jjvUttir6Uiaq92NQ2vqbbjL6D6zG+QbNrvVTigr7MXLC+AwiqvnaXB75DWRq+ntc7veOXOL6dJqC88Q2+PYBy" +
    "njyi5le+MEW7PEVNCb0YPQ++9XmOvXqDM75TFgQ+BevCPdJOLbsxjg6+LFPHvfXEGD49w589LWKCvTDKAL0DPU2+ovt+PU18Hb7p" +
    "VQ8+tI4SPQkYkb6M16A9Y2QGParbmTxBlfy9DyiYvS2mKj7bozU+bRMaPlFWN76pMJY9rXMRPmh7I7wltlq+HplIvQipQT41egO6" +
    "46x4vr8hFb4vXAi93q7YPTaFob6Roxq+EAFTO8ilFz69gmW+Ho2BvZu5Wb54Sy49kuS6PRVCLL5Q6ue7u+eZvtNdcr5eW0G+bxN9" +
    "vYB9hT1hbp++nzMrvmNyZb4ricC9Y2vBvUf8Uz4/XAg/8c3SPbUiDryn4GM+fVnFPgx/gT2p9T89bk91vjqjGD6IhoQ9eoQ9PhOk" +
    "sz3LAo28KL7ZvcNOFT5w9ZM+bPnfPSSi3ry8Kqy8+XGIvYDqbj45/Bo+AuRAvlSMjry069g990OKvmc0pb1rNNg9Opw2vbKBhb4d" +
    "zjq+18HfPbyMJb6QZDU9pXPPPSAhxD2EI0u8MfzivXtNer24jps89ITEvT10vr6+GPc9XF8hPquYPj4J11O+X5tMvox7Tz4FHds9" +
    "kOMUvjo7ir6QnTu+CLKbvb2I0728xZm+WKJ5vmGHHb75sVy+V5YePBizQz2s0Ry8JfYXvqCdMr7exlG9vvXqPNAPG7zu+zO+mkO4" +
    "vW2yy729mKS8AiqDvajGXbuxEEO+SAPxO8cDVT2hdEA+maPAPgwuBj65I2w+cpGMPmoQRD6p8Zy9/v6ovILp0j3hd9u7mnvevMwM" +
    "kz6KDxa9nQNmPivCOj7ouCO+ixmGPexC1r0WhD6+T4uVvalaL72koKs9Ba6lvrmCxT2xigW+YO8uPafMEL7Mq2C9wPGIvYuiMr0K" +
    "JDy8sLzgveSWp7zh/5y6YBHKvFECmb3GrKA+GMXSvHcbMT6JIy0+iTJfPX9Kbz6KhFI9Gj2nvdeMobuMy9W9Bm+6vTuEBb4iM8o8" +
    "ERO+PbKdt719i16+ybXyvSU5qz3jBBS+DmqZvgdwcb0BHFQ+OQ4BvGpSHj6MEQk8XB2QPa1z270mnEe9PF+FvA8x6z1U9UA9C7Sy" +
    "vbsVfb7nBaG+c+lZvlnTiLwExNW+YQKqvgAN8r6SAOG+aJyUvvIosL64Pby+yWWlvkVd0r0lC/E99jRLvpdqub2IImm86pCmvd1j" +
    "Eb3vJcO9S3FmvQAqsT0lCBC+SSHUvdFfGz4+GCY+YDfTvaAzsL3pBUu+003KvAXzhr3lNU09cwzTPdI3Hz64O0O+H9LTvfyhFj6c" +
    "+so99VHVPCJAdL5/crS892+OvopXGr6Jbyc+1QS5PSYYYT15mVm+GswzPY1sXz5b3w8+YBVAOypZ2L28SwQ+8oA0PBLrdT4wJaq+" +
    "cWO4vVGxFb4eMF++q42WPKKKzL2Dlru+7ajVvkhU7r2QQqu8Xk7zPe20Mz6mQiA9wRw5vgu8xjthOIG9j4zyPbZy0z4fcN+9PtvS" +
    "PQzvIb68aRE+E5qYPjmyuDylDxy+5vKgu5lDBT7V3+Y+6PeTPal/Bb49gQm+WmtjO6lDVD5t9hU84BPQPQiUkbymhdK9tVOHvYtU" +
    "sb2F+fk9+ZJFPhMX1Lz50Ja8Sbc0vqEbrL2oVPG8IzxHvhEi/b1NyLm+78/qvaNb0b0ZCb69jysZPgA6HL4jVmi+9yUWvvEdGb5d" +
    "esw98HyVPAeZcD7UNt09jHYMva50Vb1Xko29AP0KPoerKD6Cdka+SKPxPX7ds73Jfj897nEevt2b971+6qE81JwovmkgAz20ipK+" +
    "pAmDvmLPpjxWD+u9e9JTvTVJVb7O00y9jzeJvTA7hr67kyQ9ZQ83vroDxL2B6ca9N8qEvS4BUD2wnKU9raEQvno+F74KPdk9R+vt" +
    "va/Dwr2Ohoq+qNDvvH0mMD5Z87a95/Puvd5xFr5qF328utq+PqNL2b0cvpW9ss1dvAVHwzxejw4+Q2G2PTt7V7vjmZ6+SbdOvuJW" +
    "Ab5zZuo9UYzyPPw1Wr1mDI6+pW1IvfkltL0cn9e929+VvYGlVr7Aohm+Sc0/PKEyB76puw++3/IPvv457T0Rsfi89LE4vn8f0b3/" +
    "o4M9tjI+PjJJUL4T/WO+jNm0vmElNb7QEXo+ROjGvVrtW7z68lW98YSBvT1BlT7k9hu9aBojPjpAKjzbGpA9Ii+kPnAA0T0W2pQ+" +
    "Co4VPqgaIz7D8rs+GJhAPhkukD3huMc9THCsvY7PkTzYl8I9CQxkvb14uj3UvQg9nmszPRtNQ716C14+7X97vD5FE75PM5k8R4n4" +
    "PdRQMj0Xa4S7jHGAu7b5P77Vipw9JE9fvjYW/72bcTM+3Ro4vhOBBb2VtqW+wUlZvjgyKr4HB4Y7QpF4PYUooD3eBxe9VKBnvIIW" +
    "3b1rZNw9GfcZPpG+Ir6mM8S9236PvWkFSL3YHQK+cizKPKjG3jxdfve8radXvtuw2DwUywk+RcTsPdgVR71Izxg93SWJPjVB0D3s" +
    "HB4+qYqqPmomnDzflI29XdK2vVecDb5UrEu9372KPU1TGr76Wqe75OSBPIpRNL1IZNQ9kulsvn/zx723HZi9nrdyPZ05OD4mUqe8" +
    "nH5VPWUEnT2ABpu91EL7Pc9bPD2CwuU9nKUoPuJ2Trv2U6+9R44vvmHmOb7CwUy+0qXhvKAa1r1+LyG+6nmgvYAAXL2fOJA8Kmo4" +
    "vfa50Lwsb3u9jG2uPKx+hj1cIQO+iy+ePT1uKT4Z8xQ9Wq9rvvFSET6arGk+wi2jPi2QP77KQci+iceYuaMQTb1JKeu9iff4vUnl" +
    "/T0B5Z07YwYivZbjLr2qOpA9wXYzvLU8bz0C8sW8lR6zPUEv7jwDyL89CfumvZRGxjytsVu9YAiRvf8vc71CjHe+aC8Nvq3lgb7i" +
    "k9S9hGK5PQgs4LvV/T++XDJivkH+u7384G67kQ1NvuMtBL7928G9vbUnO+oZHTzLBEk9Ax6FPkB+AD3PoIq9zSprvWJ5Qj43XFE8" +
    "nzUJvtjzTb6JleG96VYjvg4UTb2hgX2+2jMnvt0+cj3HOES9xTqfvAZzLb5Berk7se2avWMlLL5kgLS9/Qcqvnvk4b1uKRu9IEIs" +
    "Pif/WD6aH209WGUOvUOn0r0i19o9Zfs/PUkHRL2XuEO+nl3wvQ/zQ775MwW+60MlvodojL4Xdum9tbcWu8XICb3Igyy8Al0lvnjm" +
    "Cb1dnkk8VoACPQmZ5z2YXZi9jSUQvazG4rzOBAw+66GCu7Ov9b3q0U47HRdLPV08DL0weYO9WvzLvaY9or2Sfcy9Npm6vPqNBj3U" +
    "UZ29WZqBPQKtvb26P2++wBE0vlJy+L3XD/I9NF/OOA8zLb7OoBK+SUK2vdNXv70kYrm9JsCZvdiXpL2L6sS88H7nvHcunzzQbEM+" +
    "hS5RPs1kljqId++9rTFxPjNWYj7cYrM9f9CBvpFBo72sXnW+cv0OPqpfaj6sczW+BFeDvfRlML4Bwka9BbkAvhAenb0P+4m9rTP5" +
    "vdKnd71nb5k9BlqrvTAKJL6HPMY9UkHWPPwo7bz9i+Y9izStPEtycT7Fhw0+gUAwvlxNgz7w6Rk+N7cdvsMVqLtm2Na9lb8BPelU" +
    "A75WnYM8YPnMvd1GJz375649pmeBvvVumjyeHHC76pmpvFMYGr2fvLc9qB32vXT4i73Ojpu98AXaO8Ba/z3PUQG9VZWOvtTxtD3N" +
    "AL89JJRTPbnFUT6Y4pI+XpEoPXunLb5ZxLU878INveBcnz2VL/Y8SPPwvXkcBb6x9Q89HJh+PYTyAD5nW9S92ZRzviH/BjwPk3Q9" +
    "eD1JPthSdDyiwlK98fYHPH+pxDyDIB2+7NJovuHZMr7uS7K9ltWnvYHNzTwjzEu+LRCfvtlehr5/OFW+NpcBvn/6wLyUkh++wLsW" +
    "vtq40b2wftA9bS8jPdL/KD4zkGK9Il0hvaZ74z3YZW894SzKPm0RFT0ggtA8ElMGPmHG0T5b5PA+Z/j1u/gV3zzBWcY8pSHbvLN/" +
    "Ar6bw907R6PDPZH2eD3C1LK9sRPlPGEZ372bX6U9Af1bPE2kGj3QAXw+f6e/tzbprL3u91m9QG1+vbQ4uj2I6hg8xpAtPYxpJL7B" +
    "byy8NjdWvfKuMT6teU09fhPOvU8dTLwLNEk9J+Uevq5kYz04dMk9FCAHvoEj1jyAMqg8efyWPXsy/D3i7ia9VSv8PdGlkDwjSMC9" +
    "7Q8wPeVoGj1SRtq92LdwvAmn6jz7lp66MpILviCdvb7CVg8+Dm6SvbY6RD5SXFg+Mp3zu3Apsz1a2g89ShSMPFmYaDw5Tyg9b6hy" +
    "vQeaXby1Acy99NoJvr07W72qzFc9rWUMvoKT+b30IQK+ePcBvkbg3j10tbk96BdwvSSdmb14S9W9pQVZPgTOWD7iqow9IxmCvsjs" +
    "JL7kO408iP0vPeq33T0Pzya+925/vg55pDqS67u9bWCRvaKBz735u1m+y0prPTG4YzzB8le6qtYGvpugXb6ZUto8oG0jvUhwVr6j" +
    "ivu9/wbQPNxNGz1esfA9P7P1vVMlLr7SfMe9x/1QPk/sQT4sQyq9j84/PcRlYL2eDZq9oAmjvf1s3r2QnQW+ukGcvFp7Vb7kCgG+" +
    "zEFUvUc9Cb47EIO+xvxBvfqIHj2NoSW+j+1BvhRmc75HDcA9U4QBPW+FMD6p6xo+zrmIPTsvjjwlcH6+C4+NPc7ZqT0WwxU+vQAY" +
    "PmW5L76CXsG9as9NO57cQD0pdBg9bHu2vbMWBj1LfDG+lvj/vS/n9T09axO8orK9O1SoU76uqJA9/lqWu198rL2+I0Q9H3BZPDnw" +
    "KD1pEZ+9hcQ1PVrinT3UhoG72WQ3PDhibD47XxA9RAsSvkacybuCd+I9A6IjPl83s73kAku+b0FLvXJexbrmeR29NOggvalkkDyX" +
    "SlU7TxA/vqfNhD5WYvY7k2Bzvii8U76uokk9l1TpPSQIGb6uAZO+wEY9vvCO17wKUma+VEIOvnIqU760YA6+i2SjvRhDQr613wm+" +
    "1gsVvqFpZ73eoha+92BEPc9+bj2sq6y8KaCDPH56Pj7SOVw9J0CKPGNi3L0GxRs7mUcqviUG47yAZJO9vcMVvjiyS77ykSE8Zkn/" +
    "vFLUrL1HQmm9VSP5PBDhFr5dXHq8WfkxPaH7yr0AqYk9K3MMvrVHoL0jdXk9BPDyPFqVpT1J02A+qlD/Ox/1NL4JBhu8mzZbvAoP" +
    "br2eel++qps1vY4bC72tcTW+iUCIO3Hugb3bL8M9Igx0vRSGL72T6gO9VIuPvHweXzwub0I941s3vQ2WCb6dDy+9Q9IHvbhxKL1h" +
    "V/A85ZF2PoNlTr5ucYS78NUdPmOeNr6qE0C7ESt1vI9mRj45lg49fyGGvTYlVj3T6YA+75QfPgYg5L06UY290b8Dvqqrir2J82K+" +
    "7lmYvb8R+jw38k++Su9jvrec7L3xud+9cTY3PpEWRj4B6ZY9M3JmPp9ahL3nZ9A8sBSmPe5thD7Mhwo+w4ICvFeZSDwGeM89DDlw" +
    "Pjs/x73a3Ya+QJWUvVhzfD0gXMO9LPpAvlie7b3BZhu+wsSdvVlit72Vk5Q8JNzIvP6zzr1ErVa+gBG/PW5CH71aZ1S+QCpIvmGH" +
    "NL4zKvC9Bu0lPuCrN774JWO+V2ZqPe6+kr3j29Q7FQNRPpGRED9vUkw+h4gHvk+UlD4p7ok+V6mgPk+07j3A+9Q9CL2hPXk6hT54" +
    "XiU+tbNIvaHfu70jJ2e9PHf+vSlthr7HxQ++DCwIPdN5er0DkCE8vytyPohiS76xV4k9yXcDPdz8pT6nDRo+9GiQvAd1TD4W4zO+" +
    "FGkgPhfh7b2+Dy++rClfOwlk6L3TKgE96mwIvvXdVr6angU8swqWvFWeFL2rxBa+IbNlvsMK+T3YbMA9Hr8bPXaik730E5u+wSHA" +
    "PUNoBD6jHPS9LvFQvo01zb0yUKo9b4qVvoc0pr7g4wy+aYyePcZyaD3cekU9cPYqvr9ZLL65qIO+dkK0PFizuD2Wl8Y9gQe5PQpb" +
    "BL4VsYo73RYUvSp/ijw7HS++FRgDvgtXITtpAwO+JOaHvv4Kab78ck69a1hHPaahSL1z0gg+GWqnPYd4k73T0L09Ld1YPVjO0T3p" +
    "7TE8jPPvvY7iUTw17wk+JHTsPT3EOr71QZm96vwTPrdqRD3p47O91holvvAPEb2ZuuA7IrBRvl4vrb1+YcG8IIC/vWjRjb0FKA++" +
    "chDWvShK7j3UI609wlZzPHQUCL63hCi9CbcJPsgN2TypJSs8hZT5PXJI+T0Droq9/FNGPeRj6j3bzpY9Fq1JPVY6qr05f+q9VvRQ" +
    "vLr3+b2+VbS9Q+MpPvcoAb5HIB0+zJHQvUHgkb7k8Em+Op4UPl6S771AVSK+P3pxvjtGEr7N1ag9Qi3LOxLp/TySMFa+47pHvppj" +
    "Fb11jyG+LEFKvtaqpL5DA3O+Ew36PPjfn75KKqq+FWG2voXglT2vzlA+oycsvnSBfb5axF2+Y/CUPtUfzD4e+vi9ihQzPfSxpz4a" +
    "M7k+GByBvqnb2j0aKuC8rHFJvuIcTr4KSIK+RCrHPdqvbD4sl5M9BLr9PVyh8z0zQyE+dwv3PLWktL3a2i4+zH4iPpOGAb683FS+" +
    "KGRNvf5J1D0OMRC+108VPuO8ob2tJr69YNP9vDbosb2kmlk+2w92PXfqoj0UTEa91Z/svPQRHr2Vhcq8nQLsvd5CIz2+2QK9rvdz" +
    "vq+kDb30Fse9JuCIPUgki7yHLc49ifLWvTslDr6LhBG++buNvvijoD5GWSu9jq5avmq6KL0R4wS+EY52vY0URT0LRLY9t83aPbmF" +
    "bj7nLye+wxZsvp8aHr5hnZy9YUOZu7ABYj2JPJm93lzNvJFHLT4JGas9MI02Pjr2Wz2FA/g8Zg4TPhxLyz1JVoc+G6EJPTVHCjxk" +
    "Vo4+BBRePl4Pmr1F8gk+TMmiPfhsVz7STGE+PfjIvf46gb30uyK8gQw5vriVSL68JDy+V3DgvULtmzwN9hE+70MqPmeOE71KlNG9" +
    "SUtzvT69Nb3SAr07inYAvbwZDr6+Rla+70aLvhQdOr7NBsW9KzMqPV13jjlNCbm9uca2vcKmrT3kAra8mD7Gvf068DtHxS89NJIQ" +
    "vtOKN77X6UG+Tf+gvZNz+D0VhbE8w+ecvd5Hj742WMW9i8d5PuIwOz5Fzpm89SKAvkfNbrxUv/A94duWvoACk7w8i0G9ehkovkR7" +
    "iL1HhpU9f4Y+vfg0372SHII776euPeN+LD0KIUA+L79MvmERGL44Ucm8lMhXvtZEtj1cal89IbXjvVPrND74iJq9SeFFPbTeW77q" +
    "K8q9y9E9PgEDPb7JNam90avavMvP3L3k+869lz5ZPSbHIb4k7YK9/PTJPUnz9DzZIsc6SnWFPhMmZj3LG26+unGeOyX/Mr6f9kk+" +
    "MmqLPZpphToLVH8980r9vTChE74ksBi+12o8vhi2FT7VZT++Xo8yvgdhhzvotw6+jDNevQBduzzCxl+9j4k0PHk7/70ovyW9ixZa" +
    "Pi1JyT1g8Ks9zQ+AvUOn173Z/To6FOWUPllpvz3P/zy9EUasPF7Aoz07jb8+CStWPTJkLL4kgac9qe/oPc2kHD5x23A+k5M/PmyQ" +
    "DD5DPe29Mu0BvlTvXb4XSie+eoBqvhPPQ752Pci9khUqvZPmUr17GO68ZwbKvXqIub0Ov0q+x5aHvbMK7L2Ywac94dgaPSbVeb6R" +
    "9R++tNQRvQ/vh75IGdW8Ky8IPYPPFb4RsB89bt2ivkW5ED55zV4+jn2/vN95Sr4aBwW+anYwPmfpMT7fqNq8F7V0vahxGj5tWjU+" +
    "yEtnvRMoR75si+a9HefQPSBXgz2+cbc8GFZHvfSfib3fPyS+OAKZPj5zwD3Xh1S9ZApSvg0Lir2ohMA+OYaRPXxQuL3wuLW9Fjjh" +
    "PdtGnz54GyO9GfQwvpGptL0mR6g9wko1Pv1Ckrya/YW+i14mvTkxDj5a5oC9EYtvvhIyK74gHYa9TK2pvZkdUzweaPs8pyc4vkgA" +
    "fzzFNk09ecTdvcW3Or6rPEq9DaT0Pbvier46izW+p9GDvjkGAr6dEeA912RJvtsEO75I5fq9KBL6vdvkQ76roJy+qG67vXZVbL0j" +
    "cwU8Dyz0vZHPqL74dkE99WKBPb9+UT0Eugm+50CqvdI89z1C09A9wq50vijiyL3tQAG9PoqbPkiKoz0ng3W+p042vrImkbz0eIE+" +
    "kTh9OiNSj77ygqu9ppaWPquOcjyMq9m91Spzvq85hbyrFrK+msbVvvdzDL0fH/a8yWolvjcLkL6vAxe+9pR6PbqI7DvavVm+MhBY" +
    "veguBz2h8FA9GFm2vVm6nL3RhxK+EEs3PS5aIj05tQO+MHuevNZWtL2FMwU9LqPlvZODYTyPNj2+WRxqvvYeob4wa6K+WCnJvZXd" +
    "RDzhU7C9ttl/vis307zkvyG+SxInPPSagDyVPzI9DaprvE/A0zyOlQ8+HA0yvqJYD7wSZeS9e77oPdj4i72DO4G+eI+GvVQZ5b0Q" +
    "3s+94ZoSvqyx9r3zmmm+EDp3vqGds71jqwm+NLbCO2uOnb4cVFq8tdUFPfSiwbx6Jcc9995RvsA9Lz01LRI+hQ68PWJDP76qThY+" +
    "tIcqPmG9Bj4cuSE8daolvrliuj7pg1A+OhTDPX48ZLsOMRa+Abr2OyYVhT2BZnQ90mWMPWvxnb53n36+8tpuPNX5Bz7m70k+zl/d" +
    "vkMajj3sboW9snEQvsf4wL0uEtG9p0nCuwKN5brC7FW+P8LCvXuSVb5o8lI9nhwQvpK9XzwYQem9EnKovZj23r2vbBC+OclRvlZv" +
    "N77hm1y+MgQJvgVsSL4mWIm+ZDSEvrb3m72/pVk8YaSRu+lY1L4HFTe+o1UevQWquz1js/g9UsyuPU4Z+z2GP8q9hqHlvZpcEr0S" +
    "JcW9xm8Xvj/IDj3db0a9lS0MPl2PFT6dSfW9lAhVPqKVaL58v9g+gldwPd1UK7453b2+XdpEvuoqwT194b896vkqvGQgbD58qOe+" +
    "seQjO1a9S7zYKQI9T8ybvjOrkzz46cY87x+TPiAYLz4xXJi9e7uQPL7F1724jKe9+0N1PbM++Dk2MR2+dAz3Pcp83D3lc8E9wQ2P" +
    "vfRl0rwogN8971iqvTUfqT3D7DO+MTQsvpJT1z1FfzK+loOovZ3z7T4M5fc8uikjvmlfTD547869cjT9vua/qD4ixTU+zqDSPmxw" +
    "/D39L42+Gr7uvvEXvr7f/Ku8rRIDviLnRj28acM+zYttvhzW0D7tnbk8InafPTKRK7/Rk3q9/o4/PRPqBr1qqRE+7qMDvijI1DwX" +
    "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";

  let weightsCache = null;

  function loadWeights() {
    if (weightsCache) return weightsCache;
    const bin = atob(WEIGHTS_B64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    const totalFloats = bytes.byteLength / 4;
    const all = new Float32Array(totalFloats);
    for (let i = 0; i < totalFloats; i++) {
      all[i] = view.getFloat32(i * 4, true);
    }

    let off = 0;
    const take = (n) => {
      const slice = all.subarray(off, off + n);
      off += n;
      return slice;
    };

    weightsCache = {
      W1: take(8 * 1 * 5 * 5),   // (8, 1, 5, 5)
      B1: take(8),               // (8)
      W2: take(16 * 8 * 5 * 5),  // (16, 8, 5, 5)
      B2: take(16),              // (16)
      W3: take(256 * 10),        // (256, 10)
      B3: take(10),              // (10)
    };
    return weightsCache;
  }

  function forwardLogits(input28x28) {
    const { W1, B1, W2, B2, W3, B3 } = loadWeights();

    // Camada 1: Conv2D(1 -> 8, 5x5, pad=2) + ReLU -> (8, 28, 28)
    const conv1 = new Float32Array(8 * 28 * 28);
    for (let oc = 0; oc < 8; oc++) {
      const bias = B1[oc];
      const wOff = oc * 25;
      const oBase = oc * 784;
      for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
          let sum = bias;
          for (let ky = 0; ky < 5; ky++) {
            const iy = y + ky - 2;
            if (iy < 0 || iy >= 28) continue;
            const iRow = iy * 28;
            const kRow = wOff + ky * 5;
            for (let kx = 0; kx < 5; kx++) {
              const ix = x + kx - 2;
              if (ix < 0 || ix >= 28) continue;
              sum += input28x28[iRow + ix] * W1[kRow + kx];
            }
          }
          conv1[oBase + y * 28 + x] = sum > 0 ? sum : 0;
        }
      }
    }

    // Pool 1: MaxPool(2x2, stride=2) -> (8, 14, 14)
    const pool1 = new Float32Array(8 * 14 * 14);
    for (let c = 0; c < 8; c++) {
      const inBase = c * 784;
      const outBase = c * 196;
      for (let y = 0; y < 14; y++) {
        const sy = y * 2;
        for (let x = 0; x < 14; x++) {
          const sx = x * 2;
          const v00 = conv1[inBase + sy * 28 + sx];
          const v01 = conv1[inBase + sy * 28 + sx + 1];
          const v10 = conv1[inBase + (sy + 1) * 28 + sx];
          const v11 = conv1[inBase + (sy + 1) * 28 + sx + 1];
          let m = v00 > v01 ? v00 : v01;
          if (v10 > m) m = v10;
          if (v11 > m) m = v11;
          pool1[outBase + y * 14 + x] = m;
        }
      }
    }

    // Camada 2: Conv2D(8 -> 16, 5x5, pad=2) + ReLU -> (16, 14, 14)
    const conv2 = new Float32Array(16 * 14 * 14);
    for (let oc = 0; oc < 16; oc++) {
      const bias = B2[oc];
      const ocWBase = oc * 8 * 25;
      const oBase = oc * 196;
      for (let y = 0; y < 14; y++) {
        for (let x = 0; x < 14; x++) {
          let sum = bias;
          for (let ic = 0; ic < 8; ic++) {
            const iBase = ic * 196;
            const wBase = ocWBase + ic * 25;
            for (let ky = 0; ky < 5; ky++) {
              const iy = y + ky - 2;
              if (iy < 0 || iy >= 14) continue;
              const iRow = iBase + iy * 14;
              const kRow = wBase + ky * 5;
              for (let kx = 0; kx < 5; kx++) {
                const ix = x + kx - 2;
                if (ix < 0 || ix >= 14) continue;
                sum += pool1[iRow + ix] * W2[kRow + kx];
              }
            }
          }
          conv2[oBase + y * 14 + x] = sum > 0 ? sum : 0;
        }
      }
    }

    // Pool 2: MaxPool(3x3, stride=3) -> (16, 4, 4) = 256
    const feat = new Float32Array(256);
    for (let c = 0; c < 16; c++) {
      const inBase = c * 196;
      const outBase = c * 16;
      for (let y = 0; y < 4; y++) {
        const sy = y * 3;
        for (let x = 0; x < 4; x++) {
          const sx = x * 3;
          let m = -1e9;
          for (let ky = 0; ky < 3; ky++) {
            const row = inBase + (sy + ky) * 14 + sx;
            for (let kx = 0; kx < 3; kx++) {
              const v = conv2[row + kx];
              if (v > m) m = v;
            }
          }
          feat[outBase + y * 4 + x] = m;
        }
      }
    }

    // Camada Densa: MatMul(256 -> 10) + Bias
    const logits = new Float32Array(10);
    for (let cls = 0; cls < 10; cls++) {
      let sum = B3[cls];
      for (let i = 0; i < 256; i++) {
        sum += feat[i] * W3[i * 10 + cls];
      }
      logits[cls] = sum;
    }
    return logits;
  }

  function softmax(logits) {
    let maxL = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxL) maxL = logits[i];
    }
    const probs = new Float32Array(logits.length);
    let sumExp = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - maxL);
      probs[i] = e;
      sumExp += e;
    }
    for (let i = 0; i < logits.length; i++) probs[i] /= sumExp;
    return probs;
  }

  function shift28(src, dx, dy) {
    if (dx === 0 && dy === 0) return src;
    const dst = new Float32Array(784);
    for (let y = 0; y < 28; y++) {
      const sy = y - dy;
      if (sy < 0 || sy >= 28) continue;
      for (let x = 0; x < 28; x++) {
        const sx = x - dx;
        if (sx < 0 || sx >= 28) continue;
        dst[y * 28 + x] = src[sy * 28 + sx];
      }
    }
    return dst;
  }

  /**
   * Classifica um dígito 28x28 normalizado [0..1] (fundo preto=0, traço branco=1).
   * Usa ensemble leve de micro-deslocamentos (0, ±1px) para robustez a escrita manual.
   */
  function predictDigit(input28x28) {
    const shifts = [
      [0, 0, 0.50],
      [-1, 0, 0.125],
      [1, 0, 0.125],
      [0, -1, 0.125],
      [0, 1, 0.125],
    ];
    const avgProbs = new Float32Array(10);
    for (const [dx, dy, weight] of shifts) {
      const probs = softmax(forwardLogits(shift28(input28x28, dx, dy)));
      for (let c = 0; c < 10; c++) avgProbs[c] += probs[c] * weight;
    }

    let bestDigit = 0;
    let bestProb = -1;
    let secondProb = -1;
    for (let c = 0; c < 10; c++) {
      const p = avgProbs[c];
      if (p > bestProb) {
        secondProb = bestProb;
        bestProb = p;
        bestDigit = c;
      } else if (p > secondProb) {
        secondProb = p;
      }
    }

    return {
      digit: String(bestDigit),
      confidence: Number(bestProb.toFixed(4)),
      margin: Number((bestProb - secondProb).toFixed(4)),
      probs: Array.from(avgProbs, (v) => Number(v.toFixed(4))),
    };
  }

  global.DigitRecognizer = {
    predictDigit,
    loadWeights,
  };
})(window);
