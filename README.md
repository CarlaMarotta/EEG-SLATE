# SLATE

Statistical Likelihood Approach for Transition Estimation

Código utilizado en la tesis de Maestría en Ciencia de Datos del ITBA:

"Alineación de señales obtenidas de un EEG a partir de la aplicación de un algoritmo de detección de bordes de regiones en imágenes SAR"

## Objetivo

Implementar y evaluar un método de alineación de señales EEG basado en máxima verosimilitud para la detección de puntos de transición que permitan alinear señales.

## Descripción
Este repositorio contiene los scripts utilizados para la generación de señales sintéticas y pseudo-reales, la detección de puntos de transición mediante máxima verosimilitud y la evaluación de estrategias de alineación de señales EEG asociadas a potenciales relacionados con eventos (ERP).

## Organización de los scripts

Los scripts se encuentran numerados según la etapa experimental desarrollada en la tesis:

1_*: preparación y segmentación de señales.
2_*: ajuste y selección de distribuciones probabilísticas.
3_*: generación de señales sintéticas y pseudo-reales.
4_*: detección de un punto de transición con distintas distribuciones de probabilidad.
5_*: alineación y promediado con detección de un punto de transición con distintas distribuciones de probabilidad.
6_*: detección de dos puntos de transición con distintas distribuciones de probabilidad.
7_*: alineación y promediado con detección de dos puntos de transición con distintas distribuciones de probabilidad.
8_*: alineación señales pseudo reales.
9_*: alineación señales reales.

## Requisitos

pip install -r requirements.txt

## Datos

Los datos originales no se incluyen en este repositorio.
Datos pseudo reales: https://github.com/faturita/python-nerv/tree/master/dataset
Datos reales: https://www.kaggle.com/datasets/rramele/p300samplingdataset

## Autora

Carla Emilia Marotta